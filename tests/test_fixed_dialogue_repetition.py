from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from simulstream.server.speech_processors import SAMPLE_RATE
from st_backbone.model import StreamingSTState
from stream_eval.processor.fixed_processor_dialogue import (
    SwiftSTChunkProcessor,
    _dialogue_ngrams,
)


def test_dialogue_ngrams_use_cjk_char_fourgrams() -> None:
    assert _dialogue_ngrams("观众 持续鼓掌", "zh", 4) == {
        "观众持续",
        "众持续鼓",
        "持续鼓掌",
    }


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

    def generate_streaming_turn(
        self,
        src_token: torch.Tensor,
        state: StreamingSTState,
        *,
        current_num_samples: int,
        src_lang: str,
        tgt_lang: str,
        decode_config: object | None,
    ) -> tuple[torch.Tensor, StreamingSTState]:
        del src_lang, tgt_lang, decode_config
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


def _processor(fake_model: _FakeStreamingModel) -> SwiftSTChunkProcessor:
    processor = SwiftSTChunkProcessor.__new__(SwiftSTChunkProcessor)
    processor.max_speech_context_seconds = 30.0
    processor.soft_speech_context_reset_seconds = 10_000.0
    processor._uncommitted_num_samples = 0
    processor._previous_turn_repetition_suspect = False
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
