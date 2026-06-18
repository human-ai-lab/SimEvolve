from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import torch

from simulstream.server.speech_processors import SAMPLE_RATE
from simulstream.server.speech_processors.incremental_output import (
    IncrementalOutput,
)

from stream_eval.processor.base_processor import (
    BaseSwiftSTChunkProcessor,
    _empty_output,
    _load_model_config,
    _make_decode_config,
    _normalize_incremental_text,
    _resolve_checkpoint_path,
)

logger = logging.getLogger(__name__)

__all__ = [
    "SwiftSTChunkProcessor",
    "_empty_output",
    "_load_model_config",
    "_make_decode_config",
    "_normalize_incremental_text",
    "_resolve_checkpoint_path",
]


class SwiftSTChunkProcessor(BaseSwiftSTChunkProcessor):
    """Chunk-by-chunk SwiftST decoding with dialogue-style KV cache."""

    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__(config)
        self._uncommitted_num_samples = 0

    def _reset_speech_buffer(self) -> None:
        super()._reset_speech_buffer()
        self._uncommitted_num_samples = 0

    @torch.no_grad()
    def process_chunk(self, waveform: np.float32) -> IncrementalOutput:
        if self._model is None or self._device is None:
            raise RuntimeError("SwiftST model is not loaded.")

        if waveform.size == 0:
            return _empty_output()

        audio = torch.from_numpy(
            np.asarray(waveform, dtype=np.float32),
        ).to(self._device)
        chunk_seconds = float(audio.numel()) / SAMPLE_RATE
        if (
            self._stream_state is not None
            and self._speech_context_seconds + chunk_seconds
            > self.max_speech_context_seconds
        ):
            logger.debug(
                "Resetting SwiftST dialogue context: "
                "speech_context_seconds=%.3f, next_chunk_seconds=%.3f, "
                "max_speech_context_seconds=%.3f, kv_cache_len=%d, "
                "history_turns=%d, uncommitted_samples=%d.",
                self._speech_context_seconds,
                chunk_seconds,
                self.max_speech_context_seconds,
                self._current_kv_cache_len(),
                len(self._history),
                self._uncommitted_num_samples,
            )
            self.clear()

        if self._stream_state is None:
            self._reset_streaming_state()

        self._speech_context_audio = (
            audio
            if self._speech_context_audio is None
            else torch.cat([self._speech_context_audio, audio], dim=0)
        )
        self._uncommitted_num_samples += int(audio.numel())
        current_num_samples = max(1, self._uncommitted_num_samples)
        turn_start_len = self._current_kv_cache_len()
        candidate_state = self._copy_streaming_state()
        tokens, candidate_state = self._model.generate_streaming_turn(
            self._speech_context_audio,
            candidate_state,
            current_num_samples=current_num_samples,
            src_lang=self.source_language,
            tgt_lang=self.target_language,
            decode_config=self._decode_config,
        )
        self._speech_context_seconds += chunk_seconds

        text = _normalize_incremental_text(
            self._model.decode(tokens)[0],
            self.target_language,
        )
        if not text:
            return _empty_output()

        self._stream_state = candidate_state
        self._record_dialogue_turn_cache(turn_start_len)
        self._uncommitted_num_samples = 0
        self._history.append(text)

        return IncrementalOutput(
            new_tokens=[text],
            new_string=text,
            deleted_tokens=[],
            deleted_string="",
        )
