from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.server import ClientTTSCoordinator, InputPromptAudioRecorder, TTSTextTracker, normalize_tts_config
from tts.japanese import _hiragana_to_katakana


def test_tts_text_tracker_emits_only_new_suffix() -> None:
    tracker = TTSTextTracker()

    assert tracker.apply_delta("hello", "") == "hello"
    assert tracker.apply_delta(" world", "") == " world"
    assert tracker.apply_delta("there", "world") == "there"
    assert tracker.full_text == "hello there"


def test_tts_text_tracker_handles_deletions_past_synthesized_text() -> None:
    tracker = TTSTextTracker()

    assert tracker.apply_delta("abcdef", "") == "abcdef"
    assert tracker.apply_delta("XY", "cdef") == "XY"

    assert tracker.full_text == "abXY"
    assert tracker.synthesized_length == len("abXY")


def test_tts_coordinator_flushes_cjk_after_twelve_chars() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "zh"

    first = SimpleNamespace(new_string="前方路口左", deleted_string="", segment_end=False)
    second = SimpleNamespace(new_string="转然后直行两步", deleted_string="", segment_end=False)

    asyncio.run(coordinator.handle_output(first))
    assert coordinator.tts_request_sequence == 0
    assert coordinator.pending_tts_text == "前方路口左"

    asyncio.run(coordinator.handle_output(second))
    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == ""


def test_magictts_chinese_normalizes_numbers_before_flush() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            backend="magictts",
            flush_min_units=12,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "zh"

    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="请到12345号口",
        deleted_string="",
        segment_end=False,
    )))

    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == ""


def test_cosyvoice_chinese_keeps_digits_for_flush_counting() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            backend="cosyvoice3",
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "zh"

    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="请到12345号口",
        deleted_string="",
        segment_end=False,
    )))

    assert coordinator.tts_request_sequence == 0
    assert coordinator.pending_tts_text == "请到12345号口"


def test_tts_coordinator_flushes_english_after_twelve_words() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "en"

    output = SimpleNamespace(
        new_string="one two three four five six seven eight nine ten eleven twelve",
        deleted_string="",
        segment_end=False,
    )

    asyncio.run(coordinator.handle_output(output))

    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == ""


def test_tts_coordinator_uses_language_specific_flush_min_units() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
            flush_min_units_by_lang={"zh": 5, "en": 3},
        ),
        backend_provider=None,
    )
    coordinator.enabled = True

    coordinator.target_lang = "zh-cn"
    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="一二三四五",
        deleted_string="",
        segment_end=False,
    )))
    assert coordinator.tts_request_sequence == 1

    coordinator.target_lang = "en"
    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="one two three",
        deleted_string="",
        segment_end=False,
    )))
    assert coordinator.tts_request_sequence == 2


def test_tts_coordinator_uses_init_flush_min_units_for_first_flush_only() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
            init_flush_min_units=6,
            flush_min_units_by_lang={"zh": 18},
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "zh"

    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="一二三四五六",
        deleted_string="",
        segment_end=False,
    )))
    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == ""

    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="七八九十十一十二",
        deleted_string="",
        segment_end=False,
    )))
    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == "七八九十十一十二"


def test_tts_coordinator_waits_for_input_prompt_without_clearing_pending_text() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            backend="cosyvoice3",
            prompt_duration_seconds=3.0,
            default_speaker="default",
            speakers=[SimpleNamespace(id="default", label="Default", prompt_wav="", prompt_text="")],
            flush_min_units=12,
            init_flush_min_units=6,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "zh"

    asyncio.run(coordinator.handle_output(SimpleNamespace(
        new_string="好了，大家下午好！",
        deleted_string="",
        segment_end=False,
    )))
    assert coordinator.tts_request_sequence == 0
    assert coordinator.pending_tts_text == "好了，大家下午好！"

    sample_rate = 16000
    coordinator.accept_audio(b"\0" * sample_rate * 2 * 2, sample_rate, vad_speech_start=True)
    assert not coordinator.prompt_ready.is_set()

    prompt_became_ready = coordinator.accept_audio(b"\0" * sample_rate * 2, sample_rate)
    assert prompt_became_ready is True
    asyncio.run(coordinator.flush_pending_if_ready())

    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == ""
    asyncio.run(coordinator.close())


def test_tts_coordinator_segment_end_does_not_flush_short_text_immediately() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "en"

    output = SimpleNamespace(new_string="short text", deleted_string="", segment_end=True)

    asyncio.run(coordinator.handle_output(output))

    assert coordinator.tts_request_sequence == 0
    assert coordinator.pending_tts_text == "short text"


def test_tts_coordinator_drain_flushes_short_text_at_end_of_stream() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=SimpleNamespace(
            enabled=True,
            prompt_duration_seconds=4.0,
            prompt_wav="prompt.wav",
            flush_min_units=12,
        ),
        backend_provider=None,
    )
    coordinator.enabled = True
    coordinator.target_lang = "en"

    output = SimpleNamespace(new_string="short text", deleted_string="", segment_end=True)

    asyncio.run(coordinator.handle_output(output))
    asyncio.run(coordinator.drain())

    assert coordinator.tts_request_sequence == 1
    assert coordinator.pending_tts_text == ""


def _speaker_config(backend: str = "cosyvoice3") -> SimpleNamespace:
    values = {
        "enabled": True,
        "backend": backend,
        "flush_min_units": 12,
        "default_speaker": "default",
        "speakers": [
            SimpleNamespace(id="default", label="Default", prompt_wav="", prompt_text=""),
            SimpleNamespace(
                id="taffy",
                label="Taffy",
                prompt_wav="src/tts/prompt/Taffy.wav",
                prompt_text="src/tts/prompt/Taffy.txt",
            ),
        ],
    }
    if backend == "cosyvoice3":
        values["prompt_duration_seconds"] = 2.0
    return SimpleNamespace(**values)


def test_cosyvoice_default_speaker_records_input_prompt() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=_speaker_config("cosyvoice3"),
        backend_provider=None,
    )

    asyncio.run(coordinator.configure({"enable_tts": True, "tts_speaker": "default"}))

    assert coordinator.speaker_id == "default"
    assert coordinator.config_prompt_wav is None
    assert not coordinator.prompt_ready.is_set()

    sample_rate = 16000
    coordinator.accept_audio(b"\0" * sample_rate * 2 * 2, sample_rate, vad_speech_start=True)

    assert coordinator.prompt_ready.is_set()
    assert coordinator.prompt_recorder.prompt_wav is not None
    asyncio.run(coordinator.close())


def test_magictts_default_speaker_uses_backend_default_prompt() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=_speaker_config("magictts"),
        backend_provider=None,
    )

    asyncio.run(coordinator.configure({"enable_tts": True, "tts_speaker": "default"}))

    assert coordinator.speaker_id == "default"
    assert coordinator.prompt_ready.is_set()
    assert coordinator._active_prompt_wav() is None
    assert coordinator._active_prompt_text() is None


def test_taffy_speaker_uses_configured_prompt_for_any_backend() -> None:
    for backend in ("cosyvoice3", "magictts"):
        coordinator = ClientTTSCoordinator(
            client_id=1,
            websocket=None,
            tts_config=_speaker_config(backend),
            backend_provider=None,
        )

        asyncio.run(coordinator.configure({"enable_tts": True, "tts_speaker": "taffy"}))

        assert coordinator.speaker_id == "taffy"
        assert coordinator.prompt_ready.is_set()
        assert coordinator.config_prompt_wav is not None
        assert coordinator.config_prompt_wav.name == "Taffy.wav"
        assert coordinator._active_prompt_text() == "src/tts/prompt/Taffy.txt"


def test_invalid_tts_speaker_falls_back_to_default() -> None:
    coordinator = ClientTTSCoordinator(
        client_id=1,
        websocket=None,
        tts_config=_speaker_config("magictts"),
        backend_provider=None,
    )

    asyncio.run(coordinator.configure({"enable_tts": True, "tts_speaker": "missing"}))

    assert coordinator.speaker_id == "default"
    assert coordinator.config_prompt_wav is None


def test_websocket_handler_handles_tts_before_next_audio_output() -> None:
    from demo.server import websocket_handler

    class FakeWebSocket:
        def __init__(self):
            self.messages = iter([b"audio"])
            self.sent = []

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.messages)
            except StopIteration:
                raise StopAsyncIteration

        async def send(self, message):
            self.sent.append(message)

    class FakePool:
        acquire_timeout = 1.0

        def acquire(self):
            pool = self

            class Context:
                async def __aenter__(self):
                    return SimpleNamespace()

                async def __aexit__(self, exc_type, exc, tb):
                    return False

            return Context()

    class FakeTTSCoordinator:
        instances = []

        def __init__(self, *args, **kwargs):
            self.events = []
            FakeTTSCoordinator.instances.append(self)

        def accept_audio(self, *args, **kwargs):
            self.events.append("accept_audio")
            return False

        async def flush_pending_if_ready(self):
            self.events.append("flush_pending_if_ready")

        async def handle_output(self, output):
            self.events.append("handle_output")

        async def drain(self):
            self.events.append("drain")

        async def close(self):
            self.events.append("close")

    class FakeMessageProcessor:
        sample_rate = 16000
        last_vad_speech_start = False

        def __init__(self, client_id, speech_processor):
            pass

        def process_speech(self, message):
            return SimpleNamespace(new_string="hello", deleted_string="")

        def output_to_json(self, output):
            return "output"

        def clear(self):
            pass

    import demo.server as server_module

    original_tts = server_module.ClientTTSCoordinator
    original_processor = server_module.DemoMessageProcessor
    server_module.ClientTTSCoordinator = FakeTTSCoordinator
    server_module.DemoMessageProcessor = FakeMessageProcessor
    try:
        websocket = FakeWebSocket()
        asyncio.run(
            websocket_handler(
                websocket,
                FakePool(),
                SimpleNamespace(enabled=True),
                tts_backend_provider=object(),
            )
        )
    finally:
        server_module.ClientTTSCoordinator = original_tts
        server_module.DemoMessageProcessor = original_processor

    coordinator = FakeTTSCoordinator.instances[0]
    assert coordinator.events[:2] == ["accept_audio", "handle_output"]
    assert "drain" not in coordinator.events
    assert websocket.sent == ["output"]


def test_normalize_tts_config_defaults_to_disabled() -> None:
    config = normalize_tts_config(SimpleNamespace())

    assert config.enabled is False
    assert config.model_dir == "checkpoints/cosyvoice3"
    assert config.runtime == "subprocess"
    assert config.python == ".cosyvoice-venv/bin/python"
    assert config.japanese_preprocess == "mecab_unidic"
    assert config.instruction_prefix == "You are a helpful assistant."
    assert config.prompt_duration_seconds == 4.0
    assert config.flush_min_units == 12
    assert config.default_speaker == "default"
    assert [(speaker.id, speaker.label) for speaker in config.speakers] == [("default", "Default")]
    assert not hasattr(config, "magictts_checkpoint")
    assert not hasattr(config, "updates_per_tts")


def test_normalize_tts_config_keeps_explicit_values() -> None:
    config = normalize_tts_config(
        SimpleNamespace(
            enabled=True,
            model_dir="model",
            prompt_wav="voice.wav",
            prompt_text="prompt",
        )
    )

    assert config.enabled is True
    assert config.model_dir == "model"
    assert config.prompt_wav == "voice.wav"
    assert config.default_speaker == "configured"
    assert config.speakers[0].id == "configured"
    assert config.speakers[0].prompt_wav == "voice.wav"


def _write_fake_tts_python(path: Path, mode: str = "ok") -> None:
    script = """#!/usr/bin/env python3
import base64
import json
import sys

MODE = __MODE__
WAV = base64.b64encode(b"RIFFfakewav").decode("ascii")
for line in sys.stdin:
    request = json.loads(line)
    action = request.get("action")
    if action == "shutdown":
        print(json.dumps({"ok": True, "shutdown": True}), flush=True)
        break
    if MODE == "error" and action == "synthesize":
        print(json.dumps({"id": request.get("id"), "ok": False, "error": "boom"}), flush=True)
        continue
    if action == "warmup":
        response = {"id": request.get("id"), "ok": True}
    elif action == "synthesize":
        response = {
            "id": request.get("id"),
            "ok": True,
            "chunk": {"text": request["text"], "sample_rate": 24000, "wav_bytes": WAV},
        }
    elif action == "stream_synthesize":
        response = {
            "id": request.get("id"),
            "ok": True,
            "chunks": [
                {"text": request["text"], "sample_rate": 24000, "wav_bytes": WAV},
                {"text": request["text"], "sample_rate": 24000, "wav_bytes": WAV},
            ],
        }
    else:
        response = {"id": request.get("id"), "ok": False, "error": "unsupported"}
    print(json.dumps(response), flush=True)
""".replace("__MODE__", repr(mode))
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def test_build_tts_backend_defaults_to_subprocess_runtime() -> None:
    from tts import SubprocessTTSBackend, build_tts_backend

    backend = build_tts_backend(SimpleNamespace(backend="cosyvoice3"), ROOT_DIR)

    assert isinstance(backend, SubprocessTTSBackend)


def test_subprocess_tts_backend_synthesize_decodes_worker_wav(tmp_path) -> None:
    from tts import SubprocessTTSBackend

    fake_python = tmp_path / "fake-python"
    _write_fake_tts_python(fake_python)
    backend = SubprocessTTSBackend(
        SimpleNamespace(backend="cosyvoice3", python=str(fake_python)),
        ROOT_DIR,
    )

    try:
        backend.warmup()
        chunk = backend.synthesize("hello", "en", "prompt.wav")
    finally:
        backend.shutdown()

    assert chunk.text == "hello"
    assert chunk.sample_rate == 24000
    assert chunk.wav_bytes == b"RIFFfakewav"


def test_subprocess_tts_backend_stream_synthesize_decodes_chunks(tmp_path) -> None:
    from tts import SubprocessTTSBackend

    fake_python = tmp_path / "fake-python"
    _write_fake_tts_python(fake_python)
    backend = SubprocessTTSBackend(
        SimpleNamespace(backend="cosyvoice3", python=str(fake_python)),
        ROOT_DIR,
    )

    try:
        chunks = list(backend.stream_synthesize("hello", "en", "prompt.wav"))
    finally:
        backend.shutdown()

    assert [chunk.wav_bytes for chunk in chunks] == [b"RIFFfakewav", b"RIFFfakewav"]


def test_subprocess_tts_backend_propagates_worker_errors(tmp_path) -> None:
    from tts import SubprocessTTSBackend

    fake_python = tmp_path / "fake-python"
    _write_fake_tts_python(fake_python, mode="error")
    backend = SubprocessTTSBackend(
        SimpleNamespace(backend="cosyvoice3", python=str(fake_python)),
        ROOT_DIR,
    )

    try:
        with pytest.raises(RuntimeError, match="boom"):
            backend.synthesize("hello", "en", "prompt.wav")
    finally:
        backend.shutdown()


def test_build_tts_backend_supports_magictts_inprocess_runtime(monkeypatch) -> None:
    from tts import build_tts_backend
    from tts.magictts import MagicTTSBackend

    monkeypatch.setattr(MagicTTSBackend, "_validate_config", lambda self: None)
    backend = build_tts_backend(SimpleNamespace(backend="magictts", runtime="inprocess"), ROOT_DIR)

    assert isinstance(backend, MagicTTSBackend)


def test_normalize_tts_config_uses_inprocess_for_magictts_defaults() -> None:
    config = normalize_tts_config(SimpleNamespace(backend="magictts"))

    assert config.runtime == "inprocess"
    assert config.python == ".venv/bin/python"


def test_normalize_tts_config_merges_common_and_backend_sections() -> None:
    config = normalize_tts_config(
        SimpleNamespace(
            common=SimpleNamespace(
                enabled=True,
                backend="magictts",
                flush_min_units=16,
                default_speaker="taffy",
                speakers=[
                    SimpleNamespace(id="default", label="Default", prompt_wav="", prompt_text=""),
                    SimpleNamespace(id="taffy", label="Taffy", prompt_wav="voice.wav", prompt_text="prompt.txt"),
                ],
            ),
            cosyvoice3=SimpleNamespace(
                runtime="subprocess",
                python=".cosyvoice-venv/bin/python",
                model_dir="cosy-model",
            ),
            magictts=SimpleNamespace(
                runtime="inprocess",
                python=".venv/bin/python",
                magictts_checkpoint="magic.pt",
            ),
        )
    )

    assert config.enabled is True
    assert config.backend == "magictts"
    assert config.prompt_wav == ""
    assert config.prompt_text == ""
    assert config.default_speaker == "taffy"
    assert [(speaker.id, speaker.prompt_wav) for speaker in config.speakers] == [
        ("default", ""),
        ("taffy", "voice.wav"),
    ]
    assert config.flush_min_units == 16
    assert config.runtime == "inprocess"
    assert config.python == ".venv/bin/python"
    assert config.magictts_checkpoint == "magic.pt"
    assert not hasattr(config, "prompt_duration_seconds")
    assert not hasattr(config, "model_dir") or config.model_dir != "cosy-model"


def test_normalize_tts_config_merges_cosyvoice_section() -> None:
    config = normalize_tts_config(
        SimpleNamespace(
            common=SimpleNamespace(backend="cosyvoice3", prompt_wav="voice.wav"),
            cosyvoice3=SimpleNamespace(model_dir="cosy-model", prompt_duration_seconds=2.5),
            magictts=SimpleNamespace(magictts_checkpoint="magic.pt"),
        )
    )

    assert config.backend == "cosyvoice3"
    assert config.runtime == "subprocess"
    assert config.prompt_wav == "voice.wav"
    assert config.default_speaker == "configured"
    assert config.speakers[0].prompt_wav == "voice.wav"
    assert config.model_dir == "cosy-model"
    assert config.prompt_duration_seconds == 2.5
    assert not hasattr(config, "magictts_checkpoint")


def test_run_demo_uses_second_argument_for_tts_enabled() -> None:
    script = (ROOT_DIR / "demo" / "run_demo.sh").read_text(encoding="utf-8")

    assert "device_arg=${1:-${DEVICE:-}}" in script
    assert "tts_enabled_arg=${2:-${TTS_ENABLED:-}}" in script


def test_cosyvoice_backend_loads_prompt_text_from_file(tmp_path) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    prompt_text = tmp_path / "prompt.txt"
    prompt_text.write_text("参考音频的真实文本。\n", encoding="utf-8")

    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav="",
            prompt_text=str(prompt_text),
            stream=False,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )

    assert backend.prompt_text == "参考音频的真实文本。"


def test_cosyvoice_backend_keeps_literal_prompt_text(tmp_path) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav="",
            prompt_text="literal prompt",
            stream=False,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )

    assert backend.prompt_text == "literal prompt"


def test_hiragana_to_katakana() -> None:
    assert _hiragana_to_katakana("れきし テスト") == "レキシ テスト"


def test_japanese_preprocessor_formats_katakana_words() -> None:
    from tts.japanese import _JapaneseToken, _join_katakana_tokens, _normalize_token

    converted = _join_katakana_tokens(
        _normalize_token(token)
        for token in (
            _JapaneseToken("歴史", "レキシ"),
            _JapaneseToken("的", "テキ"),
            _JapaneseToken("世界", "せかい"),
            _JapaneseToken("、", "、"),
            _JapaneseToken("過去", "カコ"),
            _JapaneseToken("。", "。"),
        )
    )

    assert converted == "レキシ テキ セカイ、カコ。"


def test_japanese_preprocessor_smoke() -> None:
    pytest.importorskip("fugashi")
    from tts.japanese import JapaneseTextPreprocessor

    converted = JapaneseTextPreprocessor().to_katakana("歴史的世界。")
    assert "。" in converted
    assert converted != "歴史的世界。"


def test_cosyvoice_backend_requires_config_or_runtime_prompt(tmp_path) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav="",
            prompt_text="",
            stream=False,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )

    with pytest.raises(ValueError, match="runtime prompt audio"):
        list(backend.stream_synthesize("hello", "en"))


class _FakeCosyModel:
    sample_rate = 24000

    def __init__(self) -> None:
        self.zero_shot_args = None
        self.cross_lingual_args = None

    def inference_zero_shot(self, *args, **kwargs):
        import numpy as np

        self.zero_shot_args = args
        assert kwargs["stream"] is True
        yield {"tts_speech": np.zeros(32, dtype=np.float32)}
        yield {"tts_speech": np.ones(16, dtype=np.float32) * 0.1}

    def inference_cross_lingual(self, *args, **kwargs):
        import numpy as np

        self.cross_lingual_args = args
        assert "<|endofprompt|>" in args[0]
        assert kwargs["stream"] is True
        yield {"tts_speech": np.zeros(24, dtype=np.float32)}


def test_cosyvoice_backend_stream_synthesize_collects_chunks(tmp_path, monkeypatch) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    prompt_wav = tmp_path / "prompt.wav"
    prompt_wav.write_bytes(b"placeholder")
    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav=str(prompt_wav),
            prompt_text="prompt",
            stream=True,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )
    fake_model = _FakeCosyModel()
    monkeypatch.setattr(backend, "_load_model", lambda: fake_model)

    chunks = list(backend.stream_synthesize("hello", "en"))
    merged = backend.synthesize("hello", "en")

    assert fake_model.zero_shot_args[1] == "You are a helpful assistant.<|endofprompt|>prompt"
    assert len(chunks) == 2
    assert all(chunk.wav_bytes for chunk in chunks)
    assert merged.sample_rate == 24000
    assert len(merged.wav_bytes) > max(len(chunk.wav_bytes) for chunk in chunks)


def test_cosyvoice_backend_keeps_zero_shot_when_target_lang_differs_from_prompt(tmp_path, monkeypatch) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    prompt_wav = tmp_path / "prompt.wav"
    prompt_wav.write_bytes(b"placeholder")
    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav=str(prompt_wav),
            prompt_text="中文参考文本",
            stream=True,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )
    fake_model = _FakeCosyModel()
    monkeypatch.setattr(backend, "_load_model", lambda: fake_model)

    chunks = list(backend.stream_synthesize("hello", "en"))

    assert len(chunks) == 2
    assert fake_model.cross_lingual_args is None
    assert fake_model.zero_shot_args[0] == "hello"
    assert fake_model.zero_shot_args[1] == "You are a helpful assistant.<|endofprompt|>中文参考文本"


def test_cosyvoice_backend_uses_zero_shot_when_target_lang_matches_prompt(tmp_path, monkeypatch) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    prompt_wav = tmp_path / "prompt.wav"
    prompt_wav.write_bytes(b"placeholder")
    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav=str(prompt_wav),
            prompt_text="中文参考文本",
            stream=True,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )
    fake_model = _FakeCosyModel()
    monkeypatch.setattr(backend, "_load_model", lambda: fake_model)

    chunks = list(backend.stream_synthesize("你好", "zh"))

    assert len(chunks) == 2
    assert fake_model.cross_lingual_args is None
    assert fake_model.zero_shot_args[1] == "You are a helpful assistant.<|endofprompt|>中文参考文本"


def test_cosyvoice_backend_cross_lingual_without_prompt_text(tmp_path, monkeypatch) -> None:
    from tts.cosyvoice3 import CosyVoice3Backend

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    prompt_wav = tmp_path / "prompt.wav"
    prompt_wav.write_bytes(b"placeholder")
    backend = CosyVoice3Backend(
        SimpleNamespace(
            model_dir=str(model_dir),
            prompt_wav=str(prompt_wav),
            prompt_text="",
            stream=True,
            japanese_preprocess="mecab_unidic",
        ),
        ROOT_DIR,
    )
    fake_model = _FakeCosyModel()
    monkeypatch.setattr(backend, "_load_model", lambda: fake_model)

    chunks = list(backend.stream_synthesize("hello", "en"))

    assert len(chunks) == 1
    assert chunks[0].wav_bytes
    assert fake_model.cross_lingual_args[0] == "You are a helpful assistant.<|endofprompt|>hello"


def test_cosyvoice_backend_encodes_browser_friendly_pcm16_wav() -> None:
    import io
    import numpy as np
    from scipy.io import wavfile
    from tts.cosyvoice3 import CosyVoice3Backend

    wav_bytes = CosyVoice3Backend._encode_wav(np.array([-1.0, 0.0, 1.0], dtype=np.float32), 24000)
    sample_rate, waveform = wavfile.read(io.BytesIO(wav_bytes))

    assert sample_rate == 24000
    assert waveform.dtype == np.int16
    assert waveform.shape == (3,)


def test_input_prompt_audio_recorder_waits_for_four_speech_seconds(tmp_path) -> None:
    recorder = InputPromptAudioRecorder(duration_seconds=4.0, root_dir=ROOT_DIR)
    sample_rate = 16000
    almost_four_seconds = b"\0" * (sample_rate * 2 * 3)
    one_more_second = b"\0" * (sample_rate * 2)

    assert recorder.append(one_more_second, sample_rate) is None
    assert recorder.duration() == 0.0

    recorder.start_segment()
    assert recorder.append(almost_four_seconds, sample_rate) is None
    prompt_wav = recorder.append(one_more_second, sample_rate)

    assert prompt_wav is not None
    assert prompt_wav.exists()
    recorder.clear()
    assert not prompt_wav.exists()


def test_input_prompt_audio_recorder_accumulates_across_speech_segments(tmp_path) -> None:
    recorder = InputPromptAudioRecorder(duration_seconds=4.0, root_dir=ROOT_DIR)
    sample_rate = 16000
    three_seconds = b"\0" * (sample_rate * 2 * 3)
    one_second = b"\0" * (sample_rate * 2)

    recorder.start_segment()
    assert recorder.append(three_seconds, sample_rate) is None
    assert recorder.duration() == 3.0

    recorder.start_segment()
    prompt_wav = recorder.append(one_second, sample_rate)

    assert prompt_wav is not None
    assert prompt_wav.exists()
    recorder.clear()
    assert not prompt_wav.exists()


def test_vad_wrapper_emits_fixed_speech_chunks_and_keeps_remainder() -> None:
    import numpy as np
    from demo.vad_wrapper import SimulSenseVADProcessor
    from simulstream.server.speech_processors.incremental_output import IncrementalOutput

    class FakeSpeechProcessor:
        def __init__(self) -> None:
            self.lengths = []

        def process_chunk(self, waveform):
            self.lengths.append(len(waveform))
            return IncrementalOutput(["ok"], "ok", [], "")

    processor = SimulSenseVADProcessor.__new__(SimulSenseVADProcessor)
    processor.speech_chunk_samples = 32000
    processor.speech_buffer = np.zeros(80000, dtype=np.float32)
    processor.speech_processor = FakeSpeechProcessor()

    outputs = processor._emit_ready_speech_chunks()

    assert len(outputs) == 2
    assert processor.speech_processor.lengths == [32000, 32000]
    assert processor.speech_buffer is not None
    assert len(processor.speech_buffer) == 16000


def test_vad_wrapper_segment_end_flushes_remainder() -> None:
    import numpy as np
    from demo.vad_wrapper import SimulSenseVADProcessor
    from simulstream.server.speech_processors.incremental_output import IncrementalOutput

    class FakeSpeechProcessor:
        def __init__(self) -> None:
            self.lengths = []
            self.end_calls = 0

        def process_chunk(self, waveform):
            self.lengths.append(len(waveform))
            return IncrementalOutput(["ok"], "ok", [], "")

        def end_of_stream(self):
            self.end_calls += 1
            return IncrementalOutput([], "", [], "")

    processor = SimulSenseVADProcessor.__new__(SimulSenseVADProcessor)
    processor.speech_chunk_samples = 32000
    processor.speech_buffer = np.zeros(16000, dtype=np.float32)
    processor.speech_processor = FakeSpeechProcessor()

    outputs = processor._flush_current_speech_segment()

    assert len(outputs) == 2
    assert processor.speech_processor.lengths == [16000]
    assert processor.speech_processor.end_calls == 1
    assert processor.speech_buffer is None


def test_vad_wrapper_does_not_send_non_speech_to_st() -> None:
    import numpy as np
    from demo.vad_wrapper import SimulSenseVADProcessor

    class FakeSpeechProcessor:
        def __init__(self) -> None:
            self.calls = 0

        def process_chunk(self, waveform):
            self.calls += 1
            raise AssertionError("non-speech audio should not reach ST")

        def tokens_to_string(self, tokens):
            return "".join(tokens)

    processor = SimulSenseVADProcessor.__new__(SimulSenseVADProcessor)
    processor.window_size_samples = 512
    processor.residual_audio = None
    processor.previous_audio_chunk = None
    processor.speech_buffer = None
    processor.audio_cursor_position = 0
    processor.in_speech = False
    processor.vad_clear_silence_samples = 0
    processor._silent_samples_since_speech = 0
    processor._silence_auto_cleared = False
    processor.vad_iterator = lambda chunk, return_seconds=False: None
    processor.speech_processor = FakeSpeechProcessor()

    output = processor.process_chunk(np.zeros(1024, dtype=np.float32))

    assert output.new_string == ""
    assert processor.speech_processor.calls == 0
    assert processor.speech_buffer is None


def test_vad_wrapper_waits_until_minimum_speech_buffer() -> None:
    import numpy as np
    from demo.vad_wrapper import SimulSenseVADProcessor

    class FakeSpeechProcessor:
        def process_chunk(self, waveform):
            raise AssertionError("process_chunk should not be called")

    processor = SimulSenseVADProcessor.__new__(SimulSenseVADProcessor)
    processor.speech_chunk_samples = 32000
    processor.speech_buffer = np.zeros(31999, dtype=np.float32)
    processor.speech_processor = FakeSpeechProcessor()

    assert processor._emit_ready_speech_chunks() == []
    assert len(processor.speech_buffer) == 31999


def test_magictts_compat_loads_and_saves_soundfile_audio(tmp_path) -> None:
    import torch

    from tts.magictts_compat import load_audio_24k_mono
    from tts.magictts_compat import load_audio_with_soundfile
    from tts.magictts_compat import save_audio_with_soundfile

    wav_path = tmp_path / "compat.wav"
    audio = torch.stack([
        torch.linspace(-0.5, 0.5, 2400),
        torch.linspace(0.5, -0.5, 2400),
    ])

    save_audio_with_soundfile(wav_path, audio, 24000)

    loaded, sample_rate = load_audio_with_soundfile(wav_path)
    assert sample_rate == 24000
    assert loaded.shape == (2, 2400)

    mono, frames = load_audio_24k_mono(wav_path, sample_rate=24000, hop_length=256)
    assert mono.shape == (1, 2400)
    assert frames == 2400 / 256
