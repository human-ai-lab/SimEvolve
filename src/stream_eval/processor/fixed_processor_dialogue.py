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
_CJK_LANGUAGES = {"ja", "ko", "zh", "zh-cn", "zh-tw"}
_DIALOGUE_REPETITION_NGRAM = 4
_DIALOGUE_REPETITION_RATIO_THRESHOLD = 0.7

__all__ = [
    "SwiftSTChunkProcessor",
    "_empty_output",
    "_load_model_config",
    "_make_decode_config",
    "_normalize_incremental_text",
    "_resolve_checkpoint_path",
]


def _ends_with_terminal_punctuation(text: str) -> bool:
    stripped = text.strip().rstrip('\"\'”’）)]】》')
    return stripped.endswith((".", "!", "?", "。", "！", "？"))


class SwiftSTChunkProcessor(BaseSwiftSTChunkProcessor):
    """Chunk-by-chunk SwiftST decoding with dialogue-style KV cache."""

    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__(config)
        self.soft_speech_context_reset_seconds = float(
            getattr(config, "soft_speech_context_reset_seconds", 15.0)
        )
        self._uncommitted_num_samples = 0
        self._previous_turn_repetition_suspect = False

    def _reset_speech_buffer(self) -> None:
        super()._reset_speech_buffer()
        self._uncommitted_num_samples = 0
        self._previous_turn_repetition_suspect = False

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
        if self._has_dialogue_ngram_repetition(text):
            logger.debug(
                "Dropping SwiftST dialogue turn due to repeated %d-gram: %r",
                _DIALOGUE_REPETITION_NGRAM,
                text[:80],
            )
            return _empty_output()

        self._stream_state = candidate_state
        self._record_dialogue_turn_cache(turn_start_len)
        self._uncommitted_num_samples = 0
        self._update_dialogue_repetition_suspect(text)
        self._history.append(text)
        if self._should_reset_after_punctuated_translation(text):
            self._reset_dialogue_context(
                reason="punctuated_translation_after_soft_limit",
                text_preview=text[:80],
            )

        return IncrementalOutput(
            new_tokens=[text],
            new_string=text,
            deleted_tokens=[],
            deleted_string="",
        )

    def _has_dialogue_ngram_repetition(self, text: str) -> bool:
        repeat_ratio = self._previous_turn_repeat_ratio(text)
        return (
            repeat_ratio >= _DIALOGUE_REPETITION_RATIO_THRESHOLD
            and self._previous_turn_repetition_suspect
        )

    def _update_dialogue_repetition_suspect(self, text: str) -> None:
        self._previous_turn_repetition_suspect = (
            self._previous_turn_repeat_ratio(text)
            >= _DIALOGUE_REPETITION_RATIO_THRESHOLD
        )

    def _previous_turn_repeat_ratio(self, text: str) -> float:
        if not self._history:
            return 0.0

        current_ngrams = _dialogue_ngrams(
            text,
            self.target_language,
            _DIALOGUE_REPETITION_NGRAM,
        )
        if not current_ngrams:
            return 0.0

        previous_ngrams = _dialogue_ngrams(
            self._history[-1],
            self.target_language,
            _DIALOGUE_REPETITION_NGRAM,
        )
        if not previous_ngrams:
            return 0.0

        return len(current_ngrams & previous_ngrams) / len(current_ngrams)

    def _should_reset_after_punctuated_translation(self, text: str) -> bool:
        if self._speech_context_seconds <= self.soft_speech_context_reset_seconds:
            return False
        return _ends_with_terminal_punctuation(text)

    def _reset_dialogue_context(self, *, reason: str, **extra: float | int | str) -> None:
        speech_context_seconds = self._speech_context_seconds
        kv_cache_len = self._current_kv_cache_len()
        history_turns = len(self._history)
        uncommitted_seconds = float(self._uncommitted_num_samples) / SAMPLE_RATE
        self.clear()
        logger.debug(
            "Reset SwiftST dialogue context: reason=%s, "
            "speech_context_seconds=%.3f, unprocessed_seconds=%.3f, "
            "kv_cache_len=%d, history_turns=%d, extra=%s.",
            reason,
            speech_context_seconds,
            uncommitted_seconds,
            kv_cache_len,
            history_turns,
            extra,
        )


def _dialogue_ngrams(text: str, language: str, n: int) -> set[str | tuple[str, ...]]:
    if n <= 0:
        return set()

    language = language.lower()
    if language in _CJK_LANGUAGES:
        chars = "".join(text.split())
        if len(chars) < n:
            return set()
        return {chars[index : index + n] for index in range(len(chars) - n + 1)}

    words = text.split()
    if len(words) < n:
        return set()
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}
