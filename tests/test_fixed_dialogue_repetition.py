from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from typing import Any

import torch

from simulstream.server.speech_processors import SAMPLE_RATE
from st_backbone.model import StreamingSTState
from stream_eval.processor.fixed_processor_dialogue import (
    SwiftSTChunkProcessor,
    _dialogue_ngrams,
    _has_invalid_translation_marker,
)


def test_dialogue_ngrams_use_cjk_char_fourgrams() -> None:
    assert _dialogue_ngrams("观众 持续鼓掌", "zh", 4) == {
        "观众持续",
        "众持续鼓",
        "持续鼓掌",
    }


def test_invalid_translation_marker_matches_configured_markers() -> None:
    assert _has_invalid_translation_marker("[Music]")
    assert _has_invalid_translation_marker("prefix [Speaker] suffix")
    assert _has_invalid_translation_marker("（音乐）")
    assert not _has_invalid_translation_marker("normal translation")


class _FakeStreamingModel:
    def __init__(self, decode_texts: list[str], *, system_len: int = 5) -> None:
        self.decode_texts = decode_texts
        self.system_len = system_len
        self.generate_calls: list[dict[str, Any]] = []
        self.init_calls = 0

    def init_streaming_state(self, *, src_lang: str, tgt_lang: str) -> StreamingSTState:
        del src_lang, tgt_lang
        self.init_calls += 1
        return StreamingSTState(past_key_values=self._cache(self.system_len))

    def init_speech_encoder_cache_state(self) -> None:
        return None

    def clear_speech_encoder_cache_state(self, state: object | None) -> None:
        del state

    def generate_streaming_turn(
        self,
        src_token: torch.Tensor,
        state: StreamingSTState,
        *,
        current_num_samples: int,
        src_lang: str,
        tgt_lang: str,
        decode_config: object | None,
        speech_encoder_cache_state: object | None = None,
        is_final: bool = False,
    ) -> tuple[torch.Tensor, StreamingSTState]:
        del src_lang, tgt_lang, decode_config, speech_encoder_cache_state, is_final
        old_len = int(state.past_key_values[0][0].shape[-2])
        self.generate_calls.append(
            {
                "src_num_samples": int(src_token.numel()),
                "current_num_samples": current_num_samples,
                "input_cache_len": old_len,
            }
        )
        return torch.tensor([[len(self.generate_calls)]], dtype=torch.long), StreamingSTState(
            past_key_values=self._cache(old_len + 3)
        )

    def decode(self, tokens: torch.Tensor) -> list[str]:
        del tokens
        index = min(len(self.generate_calls) - 1, len(self.decode_texts) - 1)
        return [self.decode_texts[index]]

    @staticmethod
    def _cache(seq_len: int) -> tuple[tuple[torch.Tensor, torch.Tensor]]:
        key = torch.arange(seq_len, dtype=torch.float32).view(1, 1, seq_len, 1)
        value = (torch.arange(seq_len, dtype=torch.float32) + 100).view(1, 1, seq_len, 1)
        return ((key, value),)


def _processor(fake_model: _FakeStreamingModel, **overrides: Any) -> SwiftSTChunkProcessor:
    processor = SwiftSTChunkProcessor.__new__(SwiftSTChunkProcessor)
    processor.history_selection_policy = overrides.get("history_selection_policy", "soft")
    processor.max_speech_context_seconds = overrides.get("max_speech_context_seconds", 30.0)
    processor.soft_speech_context_reset_seconds = overrides.get(
        "soft_speech_context_reset_seconds",
        10_000.0,
    )
    processor.fixed_history_words = overrides.get("fixed_history_words", 100)
    processor.speech_context_policy = overrides.get("speech_context_policy", "fixed_duration")
    processor.llm_context_turns = overrides.get("llm_context_turns", None)
    processor._speech_context_chunks = []
    processor._dialogue_context_seconds = 0.0
    processor._history_word_count = 0
    processor._uncommitted_num_samples = 0
    processor._previous_turn_repetition_suspect = False
    processor._system_cache_len = 0
    processor._turn_cache_boundaries = []
    processor._speech_context_seconds = 0.0
    processor._speech_context_audio = None
    processor._stream_state = None
    processor._history = []
    processor.source_language = "en"
    processor.target_language = "zh"
    processor._model = fake_model
    processor._device = torch.device("cpu")
    processor._decode_config = None
    return processor


def test_invalid_translation_marker_is_not_committed_to_kv_cache() -> None:
    fake_model = _FakeStreamingModel(
        [
            "normalopening",
            "**[Speaker]****[Speaker]****[Speaker]**",
            "normalfollowup",
        ]
    )
    processor = _processor(fake_model)
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    blocked = processor.process_chunk(audio)
    third = processor.process_chunk(audio)

    assert first.new_tokens == ["normalopening"]
    assert blocked.new_tokens == []
    assert third.new_tokens == ["normalfollowup"]
    assert processor._history == ["normalopening", "normalfollowup"]
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 8, 8]
    assert processor._current_kv_cache_len() == 11


def test_english_chunk_output_appends_trailing_space() -> None:
    fake_model = _FakeStreamingModel(["hello world"])
    processor = _processor(fake_model)
    processor.target_language = "en"
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    output = processor.process_chunk(audio)

    assert output.new_tokens == ["hello world "]
    assert output.new_string == "hello world "
    assert processor._history == ["hello world "]


def test_repeated_dialogue_fourgram_requires_two_consecutive_suspects() -> None:
    fake_model = _FakeStreamingModel(
        [
            "观众持续鼓掌",
            "观众持续鼓掌",
            "观众持续鼓掌",
            "后续正常内容",
        ]
    )
    processor = _processor(fake_model)
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    second_repeated = processor.process_chunk(audio)
    third_repeated = processor.process_chunk(audio)
    fourth = processor.process_chunk(audio)

    assert first.new_tokens == ["观众持续鼓掌"]
    assert second_repeated.new_tokens == ["观众持续鼓掌"]
    assert third_repeated.new_tokens == []
    assert fourth.new_tokens == ["后续正常内容"]
    assert processor._history == ["观众持续鼓掌", "观众持续鼓掌", "后续正常内容"]
    assert processor._current_kv_cache_len() == 14
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 8, 11, 11]
    assert [call["current_num_samples"] for call in fake_model.generate_calls] == [
        SAMPLE_RATE,
        SAMPLE_RATE,
        SAMPLE_RATE,
        2 * SAMPLE_RATE,
    ]


def test_repeat_ratio_below_threshold_does_not_start_drop_pattern() -> None:
    fake_model = _FakeStreamingModel(
        [
            "观众持续鼓掌",
            "持续鼓掌的人群",
            "持续鼓掌的人群",
        ]
    )
    processor = _processor(fake_model)
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    low_overlap = processor.process_chunk(audio)
    repeated_once = processor.process_chunk(audio)

    assert first.new_tokens == ["观众持续鼓掌"]
    assert low_overlap.new_tokens == ["持续鼓掌的人群"]
    assert repeated_once.new_tokens == ["持续鼓掌的人群"]
    assert processor._history == ["观众持续鼓掌", "持续鼓掌的人群", "持续鼓掌的人群"]
    assert processor._current_kv_cache_len() == 14


def test_repetition_check_compares_only_previous_committed_turn() -> None:
    fake_model = _FakeStreamingModel(
        [
            "观众持续鼓掌",
            "完全不同内容",
            "观众持续鼓掌",
        ]
    )
    processor = _processor(fake_model)
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    second = processor.process_chunk(audio)
    third = processor.process_chunk(audio)

    assert first.new_tokens == ["观众持续鼓掌"]
    assert second.new_tokens == ["完全不同内容"]
    assert third.new_tokens == ["观众持续鼓掌"]
    assert processor._history == ["观众持续鼓掌", "完全不同内容", "观众持续鼓掌"]
    assert processor._current_kv_cache_len() == 14


def test_punctuation_policy_resets_after_terminal_punctuation() -> None:
    fake_model = _FakeStreamingModel(["第一句。", "第二句"])
    processor = _processor(
        fake_model,
        history_selection_policy="punctuation",
        soft_speech_context_reset_seconds=10_000.0,
    )
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    second = processor.process_chunk(audio)

    assert first.new_tokens == ["第一句。"]
    assert second.new_tokens == ["第二句"]
    assert fake_model.init_calls == 2
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 5]


def test_fixed_policy_resets_after_target_unit_budget() -> None:
    fake_model = _FakeStreamingModel(["观众持续鼓掌", "第二句"])
    processor = _processor(
        fake_model,
        history_selection_policy="fixed",
        fixed_history_words=6,
    )
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    second = processor.process_chunk(audio)

    assert first.new_tokens == ["观众持续鼓掌"]
    assert second.new_tokens == ["第二句"]
    assert fake_model.init_calls == 2
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 5]


def test_kv_policy_resets_speech_without_resetting_llm_cache() -> None:
    fake_model = _FakeStreamingModel(["第一句", "第二句", "第三句"])
    processor = _processor(
        fake_model,
        history_selection_policy="kv",
        max_speech_context_seconds=2.0,
        llm_context_turns=5,
    )
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    for _ in range(3):
        processor.process_chunk(audio)

    assert fake_model.init_calls == 1
    assert [call["src_num_samples"] for call in fake_model.generate_calls] == [
        SAMPLE_RATE,
        2 * SAMPLE_RATE,
        SAMPLE_RATE,
    ]
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 8, 11]
    assert processor._current_kv_cache_len() == 14


def test_kv_policy_does_not_commit_empty_output() -> None:
    fake_model = _FakeStreamingModel(["", "后续内容"])
    processor = _processor(
        fake_model,
        history_selection_policy="kv",
        max_speech_context_seconds=15.0,
        llm_context_turns=5,
    )
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    empty = processor.process_chunk(audio)
    committed = processor.process_chunk(audio)

    assert empty.new_tokens == []
    assert committed.new_tokens == ["后续内容"]
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 5]
    assert [call["current_num_samples"] for call in fake_model.generate_calls] == [
        SAMPLE_RATE,
        2 * SAMPLE_RATE,
    ]
    assert processor._current_kv_cache_len() == 8
    assert processor._history == ["后续内容"]


def test_kv_policy_trims_dialogue_cache_to_latest_turns() -> None:
    fake_model = _FakeStreamingModel(["一", "二", "三", "四"])
    processor = _processor(
        fake_model,
        history_selection_policy="kv",
        max_speech_context_seconds=15.0,
        llm_context_turns=2,
    )
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    for _ in range(4):
        processor.process_chunk(audio)

    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 8, 11, 11]
    assert processor._current_kv_cache_len() == 11
    assert processor._turn_cache_boundaries == [(5, 8), (8, 11)]
    assert processor._history == ["三", "四"]



def test_none_policy_is_supported_by_constructor() -> None:
    processor = SwiftSTChunkProcessor(SimpleNamespace(history_selection_policy="none"))

    assert processor.history_selection_policy == "none"
    assert processor.llm_context_turns is None


def test_none_policy_does_not_reset_after_punctuation_or_fixed_budget() -> None:
    fake_model = _FakeStreamingModel(["第一句。", "第二句"])
    processor = _processor(
        fake_model,
        history_selection_policy="none",
        soft_speech_context_reset_seconds=0.0,
        fixed_history_words=1,
    )
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    second = processor.process_chunk(audio)

    assert first.new_tokens == ["第一句。"]
    assert second.new_tokens == ["第二句"]
    assert fake_model.init_calls == 1
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 8]


def test_none_policy_clear_resets_between_samples() -> None:
    fake_model = _FakeStreamingModel(["第一句", "第二句"])
    processor = _processor(fake_model, history_selection_policy="none")
    audio = torch.ones(SAMPLE_RATE, dtype=torch.float32).numpy()

    first = processor.process_chunk(audio)
    processor.clear()
    second = processor.process_chunk(audio)

    assert first.new_tokens == ["第一句"]
    assert second.new_tokens == ["第二句"]
    assert fake_model.init_calls == 2
    assert [call["input_cache_len"] for call in fake_model.generate_calls] == [5, 5]
    assert processor._history == ["第二句"]


class _FakePolicyProcessor:
    _model = None
    _device = torch.device("cpu")
    _decode_config = None
    process_outputs: list[str] = []
    final_outputs: list[str] = []
    loaded_configs: list[SimpleNamespace] = []
    instances: list["_FakePolicyProcessor"] = []

    def __init__(self, config: SimpleNamespace) -> None:
        self.config = config
        self.process_outputs = list(self.__class__.process_outputs)
        self.final_outputs = list(self.__class__.final_outputs)
        self.chunks: list[np.ndarray] = []
        self.clear_calls = 0
        self.__class__.instances.append(self)

    @classmethod
    def load_model(cls, config: SimpleNamespace) -> None:
        cls.loaded_configs.append(config)
        cls._model = SimpleNamespace(to=lambda device: None)
        cls._device = torch.device(config.device)

    def process_chunk(self, waveform: np.ndarray) -> SimpleNamespace:
        self.chunks.append(waveform)
        text = self.process_outputs.pop(0) if self.process_outputs else ""
        return SimpleNamespace(new_string=text)

    def end_of_stream(self) -> SimpleNamespace:
        text = self.final_outputs.pop(0) if self.final_outputs else ""
        return SimpleNamespace(new_string=text)

    def clear(self) -> None:
        self.clear_calls += 1


def _policy_args(**overrides: Any) -> SimpleNamespace:
    values = dict(
        model_config="model.yaml",
        checkpoint=None,
        source_language="en",
        target_language="zh",
        prompt_path="prompt.json",
        history_selection_policy="none",
        max_speech_context_seconds=30.0,
        soft_speech_context_reset_seconds=20.0,
        fixed_history_words=100,
        speech_context_policy="fixed_duration",
        llm_context_turns=None,
        llm_raw_kv_cache=False,
        beam_size=4,
        max_new_tokens=128,
        do_sample=False,
        temperature=0.0,
        top_p=None,
        top_k=None,
        device="cpu",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_simuleval_policy_reads_until_processor_outputs(monkeypatch: Any) -> None:
    from simuleval.agents.actions import ReadAction, WriteAction
    import simul_eval.fixed_policy as fixed_policy

    _FakePolicyProcessor.process_outputs = [""]
    _FakePolicyProcessor.final_outputs = []
    _FakePolicyProcessor.loaded_configs = []
    _FakePolicyProcessor.instances = []
    monkeypatch.setattr(fixed_policy, "SwiftSTChunkProcessor", _FakePolicyProcessor)
    fixed_policy.SwiftSTFixedPolicy._loaded_signature = None
    policy = fixed_policy.SwiftSTFixedPolicy(_policy_args())

    action = policy.policy(
        SimpleNamespace(source=[0.0, 0.1], source_finished=False, source_sample_rate=SAMPLE_RATE)
    )

    assert isinstance(action, ReadAction)
    assert len(_FakePolicyProcessor.instances[-1].chunks) == 1

    _FakePolicyProcessor.instances[-1].process_outputs.append("你好")
    action = policy.policy(
        SimpleNamespace(source=[0.0, 0.1, 0.2], source_finished=False, source_sample_rate=SAMPLE_RATE)
    )

    assert isinstance(action, WriteAction)
    assert action.content == "你好"
    assert action.finished is False


def test_simuleval_policy_emits_final_output_and_clears(monkeypatch: Any) -> None:
    from simuleval.agents.actions import WriteAction
    import simul_eval.fixed_policy as fixed_policy

    _FakePolicyProcessor.process_outputs = [""]
    _FakePolicyProcessor.final_outputs = ["最终"]
    _FakePolicyProcessor.loaded_configs = []
    _FakePolicyProcessor.instances = []
    monkeypatch.setattr(fixed_policy, "SwiftSTChunkProcessor", _FakePolicyProcessor)
    fixed_policy.SwiftSTFixedPolicy._loaded_signature = None
    policy = fixed_policy.SwiftSTFixedPolicy(_policy_args())

    action = policy.policy(
        SimpleNamespace(source=[0.0, 0.1], source_finished=True, source_sample_rate=SAMPLE_RATE)
    )

    assert isinstance(action, WriteAction)
    assert action.content == "最终"
    assert action.finished is True
    assert policy._finished is True
    assert _FakePolicyProcessor.instances[-1].clear_calls == 1

    policy.reset()
    assert policy._finished is False
    assert _FakePolicyProcessor.instances[-1].clear_calls == 2
