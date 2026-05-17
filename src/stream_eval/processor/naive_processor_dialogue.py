from __future__ import annotations

import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import torch
import yaml

from simulstream.server.speech_processors.base import SpeechProcessor
from simulstream.server.speech_processors.incremental_output import IncrementalOutput
from simulstream.server.speech_processors import SAMPLE_RATE

from st_backbone.model import (
    CarelessWhisperEncoderCacheState,
    DecodeConfig,
    LoraConfigSection,
    STModelConfig,
    StreamingSTState,
    create_st_model,
)

logger = logging.getLogger(__name__)


class SwiftSTChunkProcessor(SpeechProcessor):
    """A minimal SimulStream speech processor for chunk-by-chunk SwiftST decoding."""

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
        self.use_speech_encoder_kv_cache = bool(
            getattr(
                config,
                "use_speech_encoder_kv_cache",
                getattr(config, "use_encoder_kv_cache", False),
            )
        )
        self._stream_state: StreamingSTState | None = None
        self._speech_encoder_cache_state: CarelessWhisperEncoderCacheState | None = None
        self._speech_context_seconds = 0.0
        self._speech_context_audio: torch.Tensor | None = None
        self._history: list[str] = []

    @classmethod
    def load_model(cls, config: SimpleNamespace) -> None:
        if cls._model is not None:
            return

        model_config = _load_model_config(Path(config.model_config), config)
        if hasattr(config, "decode"):
            model_config.decode = _make_decode_config(config.decode, model_config.decode)

        device = torch.device(getattr(config, "device", "cuda" if torch.cuda.is_available() else "cpu"))
        logger.info("Loading SwiftST model on %s.", device)
        model = create_st_model(model_config)

        checkpoint = getattr(config, "checkpoint", None) or getattr(config, "ckpt_path", None)
        if checkpoint:
            checkpoint_path = _resolve_checkpoint_path(Path(checkpoint))
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            logger.info("Loaded SwiftST checkpoint: %s", checkpoint_path)

        model.to(device)
        model.eval()

        cls._model = model
        cls._device = device
        cls._decode_config = model_config.decode

    def process_chunk(self, waveform: np.float32) -> IncrementalOutput:
        if self._model is None or self._device is None:
            raise RuntimeError("SwiftST model is not loaded.")

        if waveform.size == 0:
            return _empty_output()

        audio = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).to(self._device)
        chunk_seconds = float(audio.numel()) / SAMPLE_RATE
        if (
            self._stream_state is not None
            and self._speech_context_seconds + chunk_seconds > self.max_speech_context_seconds
        ):
            logger.debug(
                "Resetting SwiftST streaming cache after %.3f seconds of speech context.",
                self._speech_context_seconds,
            )
            self._reset_streaming_state()

        if self._stream_state is None:
            self._reset_streaming_state()

        self._speech_context_audio = (
            audio
            if self._speech_context_audio is None
            else torch.cat([self._speech_context_audio, audio], dim=0)
        )
        tokens, self._stream_state = self._model.generate_streaming_turn(
            self._speech_context_audio,
            self._stream_state,
            current_num_samples=int(audio.numel()),
            src_lang=self.source_language,
            tgt_lang=self.target_language,
            decode_config=self._decode_config,
            speech_encoder_cache_state=self._speech_encoder_cache_state,
        )
        self._speech_context_seconds += chunk_seconds

        text = _normalize_incremental_text(
            self._model.decode(tokens)[0],
            self.target_language,
        )
        if not text:
            return _empty_output()

        self._history.append(text)

        return IncrementalOutput(
            new_tokens=[text],
            new_string=text,
            deleted_tokens=[],
            deleted_string="",
        )

    def set_source_language(self, language: str) -> None:
        self.source_language = language

    def set_target_language(self, language: str) -> None:
        self.target_language = language

    def end_of_stream(self) -> IncrementalOutput:
        return _empty_output()

    def tokens_to_string(self, tokens: list[str]) -> str:
        if self.target_language in {"ja", "ko", "zh", "zh-cn", "zh-tw"}:
            return "".join(tokens)

        return " ".join(token for token in tokens if token)

    def clear(self) -> None:
        self._clear_speech_encoder_cache_state()
        self._stream_state = None
        self._speech_context_seconds = 0.0
        self._speech_context_audio = None
        self._history.clear()

    def _reset_streaming_state(self) -> None:
        if self._model is None:
            raise RuntimeError("SwiftST model is not loaded.")

        self._clear_speech_encoder_cache_state()
        self._stream_state = self._model.init_streaming_state(
            src_lang=self.source_language,
            tgt_lang=self.target_language,
        )
        self._speech_encoder_cache_state = (
            self._model.init_speech_encoder_cache_state()
            if self.use_speech_encoder_kv_cache
            else None
        )
        self._speech_context_seconds = 0.0
        self._speech_context_audio = None

    def _clear_speech_encoder_cache_state(self) -> None:
        if self._model is not None:
            self._model.clear_speech_encoder_cache_state(self._speech_encoder_cache_state)

        self._speech_encoder_cache_state = None


def _empty_output() -> IncrementalOutput:
    return IncrementalOutput([], "", [], "")


def _normalize_incremental_text(text: str, target_language: str) -> str:
    text = text.strip()
    if target_language in {"ja", "ko", "zh", "zh-cn", "zh-tw"}:
        return re.sub(r"\s+", "", text)

    return re.sub(r"\s+", " ", text)


def _load_model_config(
    path: Path, processor_config: SimpleNamespace | None = None
) -> STModelConfig:
    with path.expanduser().open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    model_section = raw.get("model", raw)
    overrides = model_section.get("config_overrides", model_section)
    overrides = dict(overrides or {})
    runtime_overrides = getattr(processor_config, "model_config_overrides", None)
    if runtime_overrides is not None:
        if isinstance(runtime_overrides, SimpleNamespace):
            runtime_overrides = vars(runtime_overrides)
        overrides.update(dict(runtime_overrides))

    if overrides.get("lora") is not None and not isinstance(overrides["lora"], LoraConfigSection):
        overrides["lora"] = LoraConfigSection(**overrides["lora"])
    if overrides.get("decode") is not None and not isinstance(overrides["decode"], DecodeConfig):
        overrides["decode"] = DecodeConfig(**overrides["decode"])

    for key in ("careless_whisper_source_dir", "prompt_path", "decode_config_path"):
        if overrides.get(key) is not None:
            overrides[key] = Path(overrides[key])

    return STModelConfig(**overrides)


def _resolve_checkpoint_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_file():
        return path

    if path.is_dir():
        candidates = sorted(path.glob("model/pp_*/tp_*/sdp_*.pt"))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise RuntimeError(
                "Checkpoint directory contains multiple model shards. Pass the "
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
