from __future__ import annotations

import copy
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
import yaml

from simulstream.server.speech_processors.base import SpeechProcessor
from simulstream.server.speech_processors.incremental_output import (
    IncrementalOutput,
)

from st_backbone.model import (
    DecodeConfig,
    LoraConfigSection,
    STModelConfig,
    StreamingSTState,
    create_st_model,
    _past_key_values_len,
)

logger = logging.getLogger(__name__)

_CJK_LANGUAGES = {"ja", "ko", "zh", "zh-cn", "zh-tw"}


class BaseSwiftSTChunkProcessor(SpeechProcessor):
    """Shared SwiftST SimulStream processor plumbing.

    Concrete processors implement their own ``process_chunk`` strategy while
    this base class owns model loading, runtime config parsing, language
    helpers, and streaming cache lifecycle.
    """

    _model: ClassVar[torch.nn.Module | None] = None
    _device: ClassVar[torch.device | None] = None
    _decode_config: ClassVar[DecodeConfig | None] = None

    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__(config)
        self.source_language = (
            getattr(config, "source_language", None)
            or getattr(config, "source_lang", None)
            or "en"
        )
        self.target_language = (
            getattr(config, "target_language", None)
            or getattr(config, "target_lang", None)
            or "zh"
        )
        self.max_speech_context_seconds = float(
            getattr(config, "max_speech_context_seconds", 30.0)
        )
        self.max_dialogue_turns = int(getattr(config, "max_dialogue_turns", 8))
        if self.max_dialogue_turns <= 0:
            raise ValueError(
                "max_dialogue_turns must be positive, "
                f"got {self.max_dialogue_turns}."
            )
        self._dialogue_kv_window = DialogueKVWindow(self.max_dialogue_turns)
        self._stream_state: StreamingSTState | None = None
        self._speech_context_seconds = 0.0
        self._speech_context_audio: torch.Tensor | None = None
        self._history: list[str] = []

    @classmethod
    def load_model(cls, config: SimpleNamespace) -> None:
        if cls._model is not None:
            return

        model_config = _load_model_config(Path(config.model_config), config)
        if hasattr(config, "decode"):
            model_config.decode = _make_decode_config(
                config.decode,
                model_config.decode,
            )

        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(getattr(config, "device", default_device))
        logger.info("Loading SwiftST model on %s.", device)
        model = create_st_model(model_config)

        checkpoint = getattr(config, "checkpoint", None) or getattr(
            config,
            "ckpt_path",
            None,
        )
        if checkpoint:
            checkpoint_path = _resolve_checkpoint_path(Path(checkpoint))
            state = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state, strict=True)
            logger.info("Loaded SwiftST checkpoint: %s", checkpoint_path)

        model.to(device)
        model.eval()

        cls._model = model
        cls._device = device
        cls._decode_config = model_config.decode

    def set_source_language(self, language: str) -> None:
        self.source_language = language

    def set_target_language(self, language: str) -> None:
        self.target_language = language

    def end_of_stream(self) -> IncrementalOutput:
        return _empty_output()

    def tokens_to_string(self, tokens: list[str]) -> str:
        if self.target_language in _CJK_LANGUAGES:
            return "".join(tokens)

        return " ".join(token for token in tokens if token)

    def clear(self) -> None:
        self._stream_state = None
        self._dialogue_kv_window.clear()
        self._reset_speech_buffer()
        self._history.clear()

    def _reset_speech_buffer(self) -> None:
        self._speech_context_seconds = 0.0
        self._speech_context_audio = None

    def _reset_streaming_state(self) -> None:
        if self._model is None:
            raise RuntimeError("SwiftST model is not loaded.")

        self._stream_state = self._model.init_streaming_state(
            src_lang=self.source_language,
            tgt_lang=self.target_language,
        )
        self._dialogue_kv_window.reset_system_prompt(
            _past_key_values_len(self._stream_state.past_key_values)
        )
        self._reset_speech_buffer()

    def _record_dialogue_turn_cache(self, start_len: int) -> None:
        if self._stream_state is None:
            return

        self._stream_state.past_key_values = self._dialogue_kv_window.record_turn(
            self._stream_state.past_key_values,
            start_len=start_len,
        )

    def _current_kv_cache_len(self) -> int:
        if self._stream_state is None:
            return 0
        return _past_key_values_len(self._stream_state.past_key_values)

    def _copy_streaming_state(self) -> StreamingSTState:
        if self._stream_state is None:
            raise RuntimeError("SwiftST streaming state is not initialized.")
        return StreamingSTState(
            past_key_values=copy.deepcopy(self._stream_state.past_key_values)
        )


class DialogueKVWindow:
    """Retain system prompt KV and clear dialogue turns at a fixed interval."""

    def __init__(self, max_turns: int) -> None:
        self.max_turns = max_turns
        self.system_len = 0
        self._turn_lengths: list[int] = []

    def clear(self) -> None:
        self.system_len = 0
        self._turn_lengths.clear()

    def reset_system_prompt(self, system_len: int) -> None:
        self.system_len = system_len
        self._turn_lengths.clear()

    def record_turn(
        self, past_key_values: Any | None, *, start_len: int
    ) -> Any | None:
        end_len = _past_key_values_len(past_key_values)
        turn_len = end_len - start_len
        if turn_len <= 0:
            return past_key_values

        self._turn_lengths.append(turn_len)
        if len(self._turn_lengths) < self.max_turns:
            return past_key_values

        self._turn_lengths.clear()
        if end_len <= self.system_len:
            return past_key_values

        return _slice_kv_cache(
            past_key_values,
            total_len=end_len,
            prefix_len=self.system_len,
            suffix_len=0,
        )

    @property
    def turn_lengths(self) -> tuple[int, ...]:
        return tuple(self._turn_lengths)


def _slice_kv_cache(
    past_key_values: Any | None,
    *,
    total_len: int,
    prefix_len: int,
    suffix_len: int,
) -> Any | None:
    if past_key_values is None:
        return None

    if hasattr(past_key_values, "to_legacy_cache"):
        legacy_cache = past_key_values.to_legacy_cache()
        sliced = _slice_legacy_kv_cache(
            legacy_cache,
            total_len=total_len,
            prefix_len=prefix_len,
            suffix_len=suffix_len,
        )
        from_legacy = getattr(type(past_key_values), "from_legacy_cache", None)
        if from_legacy is None:
            raise TypeError(
                "Cannot prune dialogue KV cache: cache object exposes "
                "to_legacy_cache() but not from_legacy_cache()."
            )
        return from_legacy(sliced)

    if isinstance(past_key_values, tuple):
        return _slice_legacy_kv_cache(
            past_key_values,
            total_len=total_len,
            prefix_len=prefix_len,
            suffix_len=suffix_len,
        )

    raise TypeError(
        "Cannot prune dialogue KV cache of type "
        f"{type(past_key_values).__name__}. Expected a legacy tuple cache or "
        "a cache object with to_legacy_cache()/from_legacy_cache()."
    )


def _slice_legacy_kv_cache(
    value: Any,
    *,
    total_len: int,
    prefix_len: int,
    suffix_len: int,
) -> Any:
    if torch.is_tensor(value):
        if value.ndim < 2 or value.shape[-2] != total_len:
            return value

        pieces = []
        if prefix_len > 0:
            pieces.append(value[..., :prefix_len, :])
        if suffix_len > 0:
            pieces.append(value[..., total_len - suffix_len :, :])
        if not pieces:
            return value[..., :0, :]
        return torch.cat(pieces, dim=-2)

    if isinstance(value, tuple):
        return tuple(
            _slice_legacy_kv_cache(
                item,
                total_len=total_len,
                prefix_len=prefix_len,
                suffix_len=suffix_len,
            )
            for item in value
        )

    if isinstance(value, list):
        return [
            _slice_legacy_kv_cache(
                item,
                total_len=total_len,
                prefix_len=prefix_len,
                suffix_len=suffix_len,
            )
            for item in value
        ]

    if isinstance(value, dict):
        return {
            key: _slice_legacy_kv_cache(
                item,
                total_len=total_len,
                prefix_len=prefix_len,
                suffix_len=suffix_len,
            )
            for key, item in value.items()
        }

    return value


SwiftSTBaseProcessor = BaseSwiftSTChunkProcessor


def _empty_output() -> IncrementalOutput:
    return IncrementalOutput([], "", [], "")


def _normalize_incremental_text(text: str, target_language: str) -> str:
    text = text.strip()
    if target_language in _CJK_LANGUAGES:
        return re.sub(r"\s+", "", text)

    return re.sub(r"\s+", " ", text)


def _load_model_config(
    path: Path,
    processor_config: SimpleNamespace | None = None,
) -> STModelConfig:
    with path.expanduser().open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    model_section = raw.get("model", raw)
    overrides = model_section.get("config_overrides", model_section)
    overrides = dict(overrides or {})
    runtime_overrides = getattr(
        processor_config,
        "model_config_overrides",
        None,
    )
    if runtime_overrides is not None:
        if isinstance(runtime_overrides, SimpleNamespace):
            runtime_overrides = vars(runtime_overrides)
        overrides.update(dict(runtime_overrides))

    if overrides.get("lora") is not None and not isinstance(
        overrides["lora"],
        LoraConfigSection,
    ):
        overrides["lora"] = LoraConfigSection(**overrides["lora"])
    if overrides.get("decode") is not None and not isinstance(
        overrides["decode"],
        DecodeConfig,
    ):
        overrides["decode"] = DecodeConfig(**overrides["decode"])

    for key in (
        "prompt_path",
        "decode_config_path",
    ):
        if overrides.get(key) is not None:
            overrides[key] = Path(overrides[key])

    return STModelConfig(**overrides)


def _resolve_checkpoint_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_file():
        return path

    if path.is_dir():
        model_pt = path / "model.pt"
        if model_pt.is_file():
            return model_pt

        candidates = sorted(path.glob("model/pp_*/tp_*/sdp_*.pt"))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise RuntimeError(
                "Checkpoint directory contains multiple model shards. "
                "Pass the "
                f"exact shard path instead: {path}"
            )

    raise FileNotFoundError(f"SwiftST checkpoint not found: {path}")


def _make_decode_config(raw: object, fallback: DecodeConfig) -> DecodeConfig:
    if raw is None:
        return fallback
    if isinstance(raw, DecodeConfig):
        return raw
    if isinstance(raw, dict):
        return DecodeConfig(**{**fallback.__dict__, **raw})
    if isinstance(raw, SimpleNamespace):
        return DecodeConfig(**{**fallback.__dict__, **vars(raw)})

    return fallback
