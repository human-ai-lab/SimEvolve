from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import functools
import json
import logging
import re
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
from scipy.io import wavfile
import websockets
import yaml
from websockets.asyncio.server import ServerConnection, serve

from simulstream.metrics.logger import METRICS_LOGGER, setup_metrics_logger
from simulstream.server.speech_processors import SAMPLE_RATE, build_speech_processor
from simulstream.server.speech_processors.incremental_output import (
    IncrementalOutput,
    merge_incremental_outputs,
)
from tts import AudioChunk, TTSBackend, build_tts_backend


LOGGER = logging.getLogger("swiftst.demo")
ROOT_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_WEB_DIR = DEMO_DIR / "web"
_CHINESE_DIGITS = "零一二三四五六七八九"
_CHINESE_SMALL_UNITS = ("", "十", "百", "千")
_CHINESE_SECTION_UNITS = ("", "万", "亿", "兆")
_NUMBER_RE = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:,\d{3})*(?:\.\d+)?|(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")


def _is_chinese_target_lang(target_lang: str | None) -> bool:
    lang = (target_lang or "").lower()
    return lang in {"zh", "zh-cn", "zh-tw"} or lang.startswith("zh-")


def _normalize_magictts_chinese_text(text: str, target_lang: str | None, backend_name: str) -> str:
    if backend_name != "magictts" or not _is_chinese_target_lang(target_lang):
        return text
    return _NUMBER_RE.sub(lambda match: _number_text_to_chinese(match.group(0)), text)


def _number_text_to_chinese(text: str) -> str:
    sign = ""
    value = text.replace(",", "")
    if value.startswith(("-", "+")):
        sign = "负" if value[0] == "-" else ""
        value = value[1:]
    if not value:
        return text

    integer, dot, fraction = value.partition(".")
    if not integer:
        integer = "0"
    integer_text = _integer_text_to_chinese(integer)
    if dot:
        fraction_text = "".join(_CHINESE_DIGITS[int(char)] for char in fraction if char.isdigit())
        if not fraction_text:
            return sign + integer_text
        return sign + integer_text + "点" + fraction_text
    return sign + integer_text


def _integer_text_to_chinese(text: str) -> str:
    if not text or not text.isdigit():
        return text
    if len(text) > 1 and text.startswith("0"):
        return "".join(_CHINESE_DIGITS[int(char)] for char in text)

    number = int(text)
    if number == 0:
        return _CHINESE_DIGITS[0]

    sections: list[int] = []
    while number > 0:
        sections.append(number % 10000)
        number //= 10000

    parts: list[str] = []
    need_zero = False
    for index in range(len(sections) - 1, -1, -1):
        section = sections[index]
        if section == 0:
            need_zero = bool(parts)
            continue
        if need_zero or (parts and section < 1000):
            if parts[-1] != _CHINESE_DIGITS[0]:
                parts.append(_CHINESE_DIGITS[0])
        parts.append(_section_to_chinese(section) + _CHINESE_SECTION_UNITS[index])
        need_zero = False

    result = "".join(parts).replace("一十", "十", 1)
    return result


def _section_to_chinese(number: int) -> str:
    parts: list[str] = []
    zero_pending = False
    for position in range(3, -1, -1):
        unit_value = 10 ** position
        digit = number // unit_value
        number %= unit_value
        if digit == 0:
            zero_pending = bool(parts)
            continue
        if zero_pending and parts[-1] != _CHINESE_DIGITS[0]:
            parts.append(_CHINESE_DIGITS[0])
        parts.append(_CHINESE_DIGITS[digit] + _CHINESE_SMALL_UNITS[position])
        zero_pending = False
    return "".join(parts)


class TTSTextTracker:
    def __init__(self) -> None:
        self.full_text = ""
        self.synthesized_length = 0

    def apply_delta(self, new_text: str, deleted_text: str) -> str:
        if deleted_text:
            self.full_text = self.full_text[: max(0, len(self.full_text) - len(deleted_text))]
            self.synthesized_length = min(self.synthesized_length, len(self.full_text))
        if new_text:
            self.full_text += new_text

        unsynthesized = self.full_text[self.synthesized_length :]
        self.synthesized_length = len(self.full_text)
        return unsynthesized

    def clear(self) -> None:
        self.full_text = ""
        self.synthesized_length = 0


class InputPromptAudioRecorder:
    def __init__(self, duration_seconds: float, root_dir: Path) -> None:
        self.duration_seconds = duration_seconds
        self.root_dir = root_dir
        self.sample_rate: int | None = None
        self.buffer = bytearray()
        self.prompt_wav: Path | None = None
        self.collecting = False

    @property
    def ready(self) -> bool:
        return self.prompt_wav is not None

    def start_segment(self) -> None:
        if self.ready:
            return
        if not self.buffer:
            self.sample_rate = None
        self.collecting = True

    def append(self, speech_data: bytes, sample_rate: int) -> Path | None:
        if self.ready or not self.collecting or not speech_data:
            return self.prompt_wav
        self.sample_rate = sample_rate
        self.buffer.extend(speech_data)
        if self.duration() >= self.duration_seconds:
            self.prompt_wav = self._write_prompt_wav()
            self.collecting = False
        return self.prompt_wav

    def duration(self) -> float:
        if not self.sample_rate:
            return 0.0
        return len(self.buffer) / 2 / self.sample_rate

    def clear(self) -> None:
        if self.prompt_wav is not None:
            try:
                self.prompt_wav.unlink(missing_ok=True)
            except OSError:
                LOGGER.warning("Failed to remove temporary TTS prompt wav: %s", self.prompt_wav)
        self.prompt_wav = None
        self.sample_rate = None
        self.buffer = bytearray()
        self.collecting = False

    def _write_prompt_wav(self) -> Path:
        if self.sample_rate is None:
            raise RuntimeError("Cannot write prompt wav without a sample rate.")
        samples = int(round(self.duration_seconds * self.sample_rate))
        waveform = np.frombuffer(bytes(self.buffer), dtype=np.int16)[:samples]
        handle = tempfile.NamedTemporaryFile(
            suffix=".wav",
            prefix="swiftst-tts-prompt-",
            dir="/tmp",
            delete=False,
        )
        handle.close()
        path = Path(handle.name)
        wavfile.write(path, self.sample_rate, waveform)
        LOGGER.info(
            "Captured %.2fs input audio for TTS prompt: %s",
            self.duration_seconds,
            path,
        )
        return path


class TTSBackendProvider:
    def __init__(self, config: SimpleNamespace, root_dir: Path) -> None:
        self.config = config
        self.root_dir = root_dir
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="swiftst-tts",
        )
        self._backend: TTSBackend | None = None
        self._lock = asyncio.Lock()

    async def warmup(self) -> None:
        backend_name = getattr(self.config, "backend", "unknown")
        runtime = getattr(self.config, "runtime", "unknown")
        LOGGER.info("Loading TTS backend: %s.", backend_name)
        start_time = time.time()
        METRICS_LOGGER.info(json.dumps({"tts": {
            "event": "backend_warmup_start",
            "backend": backend_name,
            "runtime": runtime,
            "timestamp": start_time,
        }}, ensure_ascii=False))
        try:
            backend = await self.get()
            await self.run(backend.warmup)
        except Exception as exc:
            METRICS_LOGGER.info(json.dumps({"tts": {
                "event": "backend_warmup_error",
                "backend": backend_name,
                "runtime": runtime,
                "warmup_seconds": time.time() - start_time,
                "error": str(exc),
                "timestamp": time.time(),
            }}, ensure_ascii=False))
            raise
        LOGGER.info("Loaded TTS backend in %.3f seconds.", time.time() - start_time)
        METRICS_LOGGER.info(json.dumps({"tts": {
            "event": "backend_warmup_end",
            "backend": backend_name,
            "runtime": runtime,
            "warmup_seconds": time.time() - start_time,
            "timestamp": time.time(),
        }}, ensure_ascii=False))

    async def get(self) -> TTSBackend:
        if self._backend is not None:
            return self._backend
        async with self._lock:
            if self._backend is None:
                self._backend = await self.run(
                    build_tts_backend,
                    self.config,
                    self.root_dir,
                )
        return self._backend

    async def run(self, func, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, func, *args)

    def shutdown(self) -> None:
        backend = self._backend
        if backend is not None and hasattr(backend, "shutdown"):
            try:
                backend.shutdown()
            except Exception:  # pragma: no cover - best effort process cleanup
                LOGGER.exception("Failed to shut down TTS backend.")
        self.executor.shutdown(wait=False, cancel_futures=True)


class ClientTTSCoordinator:
    CJK_TARGET_LANGS = {"ja", "ko", "zh", "zh-cn", "zh-tw"}

    def __init__(
        self,
        client_id: int,
        websocket: ServerConnection,
        tts_config: SimpleNamespace,
        backend_provider: TTSBackendProvider | None,
    ) -> None:
        self.client_id = client_id
        self.websocket = websocket
        self.tts_config = tts_config
        self.backend_provider = backend_provider
        self.backend_name = str(getattr(tts_config, "backend", "cosyvoice3")).lower()
        self.prompt_duration_seconds = float(getattr(tts_config, "prompt_duration_seconds", 4.0))
        self.prompt_recorder = InputPromptAudioRecorder(self.prompt_duration_seconds, ROOT_DIR)
        self.prompt_ready = asyncio.Event()
        self.speakers = self._configured_speakers()
        self.default_speaker_id = str(getattr(tts_config, "default_speaker", "default")).strip() or "default"
        if self.default_speaker_id not in self.speakers:
            self.default_speaker_id = next(iter(self.speakers))
        self.speaker_id = self.default_speaker_id
        self.config_prompt_wav: Path | None = None
        self.config_prompt_text: str = ""
        self._select_speaker(self.default_speaker_id)
        self.enabled = False
        self.target_lang: str | None = None
        self.text_tracker = TTSTextTracker()
        self.pending_tts_text = ""
        self.flush_min_units = int(getattr(tts_config, "flush_min_units", 12))
        configured_init_flush_min_units = getattr(tts_config, "init_flush_min_units", None)
        self.init_flush_min_units = (
            None
            if configured_init_flush_min_units is None
            else int(configured_init_flush_min_units)
        )
        if self.init_flush_min_units is not None and self.init_flush_min_units <= 0:
            raise ValueError(f"TTS init_flush_min_units must be positive, got {self.init_flush_min_units}.")
        self.flush_min_units_by_lang = self._normalize_flush_min_units_by_lang(
            getattr(tts_config, "flush_min_units_by_lang", {})
        )
        self.has_flushed_tts = False
        self.tts_request_sequence = 0
        self.generation = 0
        self.stream_sequence = 0

    async def configure(self, metadata: dict) -> None:
        if "target_lang" in metadata:
            self.target_lang = metadata["target_lang"]
        if "tts_speaker" in metadata:
            self._select_speaker(metadata.get("tts_speaker"))

        if "enable_tts" not in metadata:
            return

        requested = bool(metadata["enable_tts"])
        if requested and not bool(getattr(self.tts_config, "enabled", False)):
            self.enabled = False
            await self.websocket.send(json.dumps({"tts_unavailable": True}))
            return

        self.enabled = requested

    async def handle_output(self, output: IncrementalOutput) -> None:
        if not self.enabled:
            return

        text = self.text_tracker.apply_delta(
            output.new_string or "",
            output.deleted_string or "",
        )
        if text.strip():
            self.pending_tts_text += self._normalize_tts_text(text)

        if self._pending_text_ready_to_flush():
            await self._flush_pending_tts_text()

    def accept_audio(
        self,
        speech_data: bytes,
        sample_rate: int,
        vad_speech_start: bool = False,
    ) -> bool:
        if not self.enabled or self.config_prompt_wav is not None or self.prompt_ready.is_set():
            return False

        if vad_speech_start:
            self.prompt_recorder.start_segment()

        prompt_wav = self.prompt_recorder.append(speech_data, sample_rate)
        if prompt_wav is not None:
            self.prompt_ready.set()
            return True
        return False

    async def flush_pending_if_ready(self) -> None:
        if self.enabled and self.prompt_ready.is_set() and self._pending_text_ready_to_flush():
            await self._flush_pending_tts_text()

    async def clear(self) -> None:
        self.generation += 1
        self.text_tracker.clear()
        self.pending_tts_text = ""
        self.has_flushed_tts = False
        if self.config_prompt_wav is None and self.backend_name != "magictts":
            self.prompt_ready.clear()
            self.prompt_recorder.clear()

    async def drain(self) -> None:
        if not self.enabled:
            return
        if not self.prompt_ready.is_set():
            self.generation += 1
            self.prompt_ready.set()
        await self._flush_pending_tts_text(force=True)

    async def close(self) -> None:
        self.prompt_recorder.clear()

    def _pending_text_ready_to_flush(self) -> bool:
        text = self.pending_tts_text.strip()
        if not text:
            return False
        return self._count_flush_units(text) >= self._flush_min_units_for_target_lang()

    def _flush_min_units_for_target_lang(self) -> int:
        if not self.has_flushed_tts and self.init_flush_min_units is not None:
            return self.init_flush_min_units
        target_lang = (self.target_lang or "").lower()
        if target_lang in self.flush_min_units_by_lang:
            return self.flush_min_units_by_lang[target_lang]
        primary_lang = target_lang.split("-", 1)[0]
        if primary_lang in self.flush_min_units_by_lang:
            return self.flush_min_units_by_lang[primary_lang]
        return self.flush_min_units

    @staticmethod
    def _normalize_flush_min_units_by_lang(value: object) -> dict[str, int]:
        mapping = _namespace_to_dict(value)
        normalized: dict[str, int] = {}
        for key, raw_units in mapping.items():
            lang = str(key).strip().lower()
            if not lang:
                continue
            units = int(raw_units)
            if units <= 0:
                raise ValueError(f"TTS flush_min_units_by_lang[{lang!r}] must be positive, got {units}.")
            normalized[lang] = units
        return normalized

    def _normalize_tts_text(self, text: str) -> str:
        return _normalize_magictts_chinese_text(text, self.target_lang, self.backend_name)

    def _count_flush_units(self, text: str) -> int:
        target_lang = (self.target_lang or "").lower()
        if target_lang in self.CJK_TARGET_LANGS:
            return sum(1 for char in text if not char.isspace())
        if target_lang:
            return len(text.split())
        return sum(1 for char in text if not char.isspace())

    async def _flush_pending_tts_text(self, force: bool = False) -> None:
        text = self.pending_tts_text.strip()
        if not text:
            self.pending_tts_text = ""
            return
        if not force and not self._pending_text_ready_to_flush():
            return

        if not self.prompt_ready.is_set():
            return

        self.pending_tts_text = ""
        self.has_flushed_tts = True
        self.tts_request_sequence += 1
        request_id = self.tts_request_sequence
        generation = self.generation
        queued_at = time.time()
        self._log_tts_event(
            "queued",
            request_id,
            generation,
            text,
            self.target_lang,
            queue_wait_seconds=0.0,
        )
        if generation != self.generation:
            self._log_tts_event(
                "stale_generation",
                request_id,
                generation,
                text,
                self.target_lang,
                current_generation=self.generation,
            )
            return

        start_time = time.time()
        self._log_tts_event(
            "start",
            request_id,
            generation,
            text,
            self.target_lang,
            queue_wait_seconds=start_time - queued_at,
        )
        await self._synthesize_and_send(text, self.target_lang, request_id, generation, start_time)

    def _log_tts_event(
        self,
        event: str,
        request_id: int,
        generation: int,
        text: str,
        target_lang: str | None,
        **extra,
    ) -> None:
        payload = {
            "id": self.client_id,
            "event": event,
            "tts_request_id": request_id,
            "generation": generation,
            "target_lang": target_lang,
            "text_chars": len(text),
            "text_preview": text[:80],
            "stream": bool(getattr(self.tts_config, "stream", False)),
            "speaker": self.speaker_id,
            "timestamp": time.time(),
        }
        payload.update({key: value for key, value in extra.items() if value is not None})
        METRICS_LOGGER.info(json.dumps({"tts": payload}, ensure_ascii=False))

    def _configured_speakers(self) -> dict[str, SimpleNamespace]:
        speakers: dict[str, SimpleNamespace] = {}
        entries = getattr(self.tts_config, "speakers", []) or []
        for entry in entries:
            values = _namespace_to_dict(entry)
            speaker_id = str(values.get("id", "")).strip()
            if not speaker_id:
                continue
            speakers[speaker_id] = SimpleNamespace(
                id=speaker_id,
                label=str(values.get("label", speaker_id)),
                prompt_wav=str(values.get("prompt_wav", "") or ""),
                prompt_text=str(values.get("prompt_text", "") or ""),
            )
        if speakers:
            return speakers

        legacy_prompt_wav = str(getattr(self.tts_config, "prompt_wav", "") or "").strip()
        legacy_prompt_text = str(getattr(self.tts_config, "prompt_text", "") or "").strip()
        if legacy_prompt_wav or legacy_prompt_text:
            speakers["configured"] = SimpleNamespace(
                id="configured",
                label="Configured Voice",
                prompt_wav=legacy_prompt_wav,
                prompt_text=legacy_prompt_text,
            )
        else:
            speakers["default"] = SimpleNamespace(id="default", label="Default", prompt_wav="", prompt_text="")
        return speakers

    def _select_speaker(self, requested_speaker: object) -> None:
        speaker_id = str(requested_speaker or "").strip() or self.default_speaker_id
        speaker = self.speakers.get(speaker_id) or self.speakers.get(self.default_speaker_id) or self.speakers["default"]
        self.speaker_id = str(speaker.id)
        self.config_prompt_wav = self._resolve_prompt_wav(getattr(speaker, "prompt_wav", ""))
        self.config_prompt_text = str(getattr(speaker, "prompt_text", "") or "").strip()
        self.prompt_ready.clear()
        if self.config_prompt_wav is not None or self.backend_name == "magictts":
            self.prompt_ready.set()

    def _resolve_prompt_wav(self, prompt_wav: str | Path | None) -> Path | None:
        text = str(prompt_wav or "").strip()
        if not text:
            return None
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = (ROOT_DIR / path).resolve()
        return path

    async def _synthesize_and_send(
        self,
        text: str,
        target_lang: str | None,
        request_id: int | None = None,
        generation: int | None = None,
        start_time: float | None = None,
    ) -> None:
        if self.backend_provider is None:
            return
        try:
            backend = await self.backend_provider.get()
            if bool(getattr(self.tts_config, "stream", False)):
                await self._stream_synthesize_and_send(backend, text, target_lang, request_id, generation, start_time)
            else:
                await self._single_synthesize_and_send(backend, text, target_lang)
            if request_id is not None and generation is not None and start_time is not None:
                self._log_tts_event(
                    "end",
                    request_id,
                    generation,
                    text,
                    target_lang,
                    synthesize_seconds=time.time() - start_time,
                )
        except Exception as exc:  # pragma: no cover - defensive around model runtime
            if request_id is not None and generation is not None:
                self._log_tts_event(
                    "error",
                    request_id,
                    generation,
                    text,
                    target_lang,
                    error=str(exc),
                    synthesize_seconds=(time.time() - start_time) if start_time is not None else None,
                )
            LOGGER.exception("Client %s TTS synthesis failed.", self.client_id)
            try:
                await self.websocket.send(json.dumps({"tts_error": str(exc)}))
            except websockets.exceptions.ConnectionClosed:
                pass

    async def _single_synthesize_and_send(
        self,
        backend: TTSBackend,
        text: str,
        target_lang: str | None,
    ) -> None:
        if self.backend_provider is None:
            return
        prompt_wav = self._active_prompt_wav()
        chunk: AudioChunk = await self.backend_provider.run(
            backend.synthesize,
            text,
            target_lang,
            prompt_wav,
            self._active_prompt_text(),
        )
        await self._send_tts_chunk(chunk)

    async def _stream_synthesize_and_send(
        self,
        backend: TTSBackend,
        text: str,
        target_lang: str | None,
        request_id: int | None = None,
        generation: int | None = None,
        start_time: float | None = None,
    ) -> None:
        self.stream_sequence += 1
        stream_id = self.stream_sequence
        chunk_index = 0
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[AudioChunk | BaseException | None] = asyncio.Queue()

        def produce() -> None:
            try:
                prompt_wav = self._active_prompt_wav()
                prompt_text = self._active_prompt_text()
                for chunk in backend.stream_synthesize(text, target_lang, prompt_wav, prompt_text):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except BaseException as exc:  # pragma: no cover - worker thread handoff
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        if self.backend_provider is None:
            return
        producer_task = loop.run_in_executor(self.backend_provider.executor, produce)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                if item.wav_bytes:
                    await self._send_tts_chunk(
                        item,
                        stream_id=stream_id,
                        chunk_index=chunk_index,
                    )
                    if request_id is not None and generation is not None:
                        self._log_tts_event(
                            "stream_chunk",
                            request_id,
                            generation,
                            text,
                            target_lang,
                            tts_stream_id=stream_id,
                            chunk_index=chunk_index,
                            chunk_bytes=len(item.wav_bytes),
                            chunk_sample_rate=item.sample_rate,
                            elapsed_since_start=(time.time() - start_time) if start_time is not None else None,
                        )
                    chunk_index += 1
            await producer_task
            await self.websocket.send(json.dumps({
                "tts_stream_end": True,
                "tts_stream_id": stream_id,
                "text": text,
            }, ensure_ascii=False))
            if request_id is not None and generation is not None:
                self._log_tts_event(
                    "stream_end",
                    request_id,
                    generation,
                    text,
                    target_lang,
                    tts_stream_id=stream_id,
                    chunks=chunk_index,
                    elapsed_since_start=(time.time() - start_time) if start_time is not None else None,
                )
        finally:
            producer_task.cancel()

    def _active_prompt_wav(self) -> Path | None:
        prompt_wav = self.config_prompt_wav or self.prompt_recorder.prompt_wav
        if prompt_wav is None and self.backend_name != "magictts":
            raise RuntimeError("TTS prompt audio is not ready yet.")
        return prompt_wav

    def _active_prompt_text(self) -> str | None:
        return self.config_prompt_text or None

    async def _send_tts_chunk(
        self,
        chunk: AudioChunk,
        stream_id: int | None = None,
        chunk_index: int | None = None,
    ) -> None:
        if not chunk.wav_bytes:
            return
        payload = {
            "tts_audio": base64.b64encode(chunk.wav_bytes).decode("ascii"),
            "sample_rate": chunk.sample_rate,
            "text": chunk.text,
        }
        if stream_id is not None:
            payload["tts_stream_id"] = stream_id
        if chunk_index is not None:
            payload["tts_chunk_index"] = chunk_index
        await self.websocket.send(json.dumps(payload, ensure_ascii=False))


class DemoMessageProcessor:
    """Buffers browser PCM by audio_step_size before forwarding to VAD."""

    def __init__(self, client_id: int, speech_processor) -> None:
        self.client_buffer = b""
        self.processed_audio_seconds = 0.0
        self.sample_rate = SAMPLE_RATE
        self.client_id = client_id
        self.speech_processor = speech_processor
        self.audio_step_size = float(
            getattr(speech_processor.config, "audio_step_size", 0.25)
        )
        self.first_audio_wall_time: float | None = None
        self.first_vad_speech_start_wall_time: float | None = None
        self.first_processor_call_wall_time: float | None = None
        self.first_non_empty_output_wall_time: float | None = None
        self.last_vad_speech_start = False

    def process_speech(self, speech_data: bytes) -> IncrementalOutput | None:
        if self.first_audio_wall_time is None and speech_data:
            self.first_audio_wall_time = time.time()
            self._log_latency_checkpoint("first_audio_received")
        self.last_vad_speech_start = False
        self.client_buffer += speech_data
        outputs: list[IncrementalOutput] = []
        step_bytes = self._step_bytes()

        while len(self.client_buffer) >= step_bytes:
            step_data = self.client_buffer[:step_bytes]
            self.client_buffer = self.client_buffer[step_bytes:]
            start_time = time.time()
            output = self._run_speech_processor(step_data)
            end_time = time.time()
            self.processed_audio_seconds += self.audio_step_size
            self._log_metrics(output, end_time - start_time)
            self._log_latency_from_output(output)
            if getattr(output, "vad_speech_start", False):
                self.last_vad_speech_start = True
            if self._has_client_output(output):
                outputs.append(output)

        if not outputs:
            return None
        return self._merge_outputs(outputs)

    def process_metadata(self, metadata: dict) -> None:
        if "sample_rate" in metadata:
            self.sample_rate = int(metadata["sample_rate"])
        if "target_lang" in metadata:
            self.speech_processor.set_target_language(metadata["target_lang"])
            LOGGER.debug("Client %s target language set to %s", self.client_id, metadata["target_lang"])
        if "source_lang" in metadata:
            self.speech_processor.set_source_language(metadata["source_lang"])
            LOGGER.debug("Client %s source language set to %s", self.client_id, metadata["source_lang"])
        if "metrics_metadata" in metadata:
            METRICS_LOGGER.info(json.dumps({"id": self.client_id, "metadata": metadata["metrics_metadata"]}))

    def end_of_stream(self) -> IncrementalOutput | None:
        outputs: list[IncrementalOutput] = []
        start_time = time.time()
        if self.client_buffer:
            output = self._run_speech_processor(self.client_buffer)
            self.processed_audio_seconds += len(self.client_buffer) / 2 / self.sample_rate
            self.client_buffer = b""
            self._log_latency_from_output(output)
            if self._has_client_output(output):
                outputs.append(output)

        output = self.speech_processor.end_of_stream()
        self._log_latency_from_output(output)
        if self._has_client_output(output):
            outputs.append(output)
        end_time = time.time()
        self._log_metrics(output, end_time - start_time)
        merged = self._merge_outputs(outputs) if outputs else None
        self.clear()
        return merged

    def clear(self) -> None:
        self.speech_processor.clear()
        self.client_buffer = b""
        self.processed_audio_seconds = 0.0
        self.sample_rate = SAMPLE_RATE
        self.first_audio_wall_time = None
        self.first_vad_speech_start_wall_time = None
        self.first_processor_call_wall_time = None
        self.first_non_empty_output_wall_time = None
        self.last_vad_speech_start = False

    def _step_bytes(self) -> int:
        samples = max(1, int(round(self.audio_step_size * self.sample_rate)))
        return samples * 2

    def _run_speech_processor(self, speech_data: bytes) -> IncrementalOutput:
        int16_waveform = np.frombuffer(speech_data, dtype=np.int16)
        float32_waveform = int16_waveform.astype(np.float32) / 2**15
        if self.sample_rate != SAMPLE_RATE and float32_waveform.size > 0:
            float32_waveform = librosa.resample(
                float32_waveform,
                orig_sr=self.sample_rate,
                target_sr=SAMPLE_RATE,
            )
        return self.speech_processor.process_chunk(float32_waveform)

    def output_to_json(self, output: IncrementalOutput) -> str:
        payload = {"new": output.new_string, "deleted": output.deleted_string}
        if getattr(output, "segment_end", False):
            payload["segment_end"] = True
        return json.dumps(payload)

    def _merge_outputs(self, outputs: list[IncrementalOutput]) -> IncrementalOutput:
        merged = merge_incremental_outputs(outputs, self.speech_processor.tokens_to_string)
        if any(getattr(output, "segment_end", False) for output in outputs):
            merged.segment_end = True
        return merged

    def _log_latency_from_output(self, output: IncrementalOutput | None) -> None:
        if output is None:
            return
        now = time.time()
        if getattr(output, "vad_speech_start", False) and self.first_vad_speech_start_wall_time is None:
            self.first_vad_speech_start_wall_time = now
            self._log_latency_checkpoint("first_vad_speech_start")
        if getattr(output, "processor_called", False) and self.first_processor_call_wall_time is None:
            self.first_processor_call_wall_time = now
            self._log_latency_checkpoint("first_processor_call")
        if (output.new_string or output.deleted_string) and self.first_non_empty_output_wall_time is None:
            self.first_non_empty_output_wall_time = now
            self._log_latency_checkpoint("first_non_empty_output")

    def _log_latency_checkpoint(self, event: str) -> None:
        now = time.time()
        elapsed = (
            0.0
            if self.first_audio_wall_time is None
            else now - self.first_audio_wall_time
        )
        payload = {
            "id": self.client_id,
            "event": event,
            "elapsed_since_first_audio": elapsed,
            "processed_audio_seconds": self.processed_audio_seconds,
        }
        LOGGER.info("Latency checkpoint: %s", json.dumps(payload, ensure_ascii=False))
        METRICS_LOGGER.info(json.dumps({"latency_checkpoint": payload}))

    def _log_metrics(self, output: IncrementalOutput, computation_time: float) -> None:
        METRICS_LOGGER.info(json.dumps({
            "id": self.client_id,
            "total_audio_processed": self.processed_audio_seconds,
            "audio_step_size": self.audio_step_size,
            "computation_time": computation_time,
            "generated_tokens": output.new_tokens,
            "deleted_tokens": output.deleted_tokens,
        }))

    @staticmethod
    def _has_client_output(output: IncrementalOutput | None) -> bool:
        return bool(output and (
            output.new_string
            or output.deleted_string
            or getattr(output, "segment_end", False)
        ))


class SpeechProcessorPool:
    def __init__(
        self,
        speech_processor_config: SimpleNamespace,
        size: int,
        acquire_timeout: float,
    ) -> None:
        self.acquire_timeout = acquire_timeout
        self.available: asyncio.Queue = asyncio.Queue(maxsize=size)
        for index in range(size):
            speech_processor = build_speech_processor(speech_processor_config)
            self._warmup_processor(speech_processor, index)
            self.available.put_nowait(speech_processor)

    @asynccontextmanager
    async def acquire(self):
        speech_processor = await asyncio.wait_for(
            self.available.get(),
            timeout=self.acquire_timeout,
        )
        try:
            yield speech_processor
        finally:
            self.available.put_nowait(speech_processor)

    @staticmethod
    def _warmup_processor(speech_processor, index: int) -> None:
        LOGGER.info("Warming up speech processor %s.", index)
        start_time = time.time()
        if hasattr(speech_processor, "warmup"):
            speech_processor.warmup()
        else:
            warmup_audio = np.zeros(max(1, int(round(speech_processor.speech_chunk_size * SAMPLE_RATE))), dtype=np.float32)
            speech_processor.process_chunk(warmup_audio)
            speech_processor.end_of_stream()
            speech_processor.clear()
        LOGGER.info("Warmed up speech processor %s in %.3f seconds.", index, time.time() - start_time)


def load_yaml_config(path: Path) -> SimpleNamespace:
    with path.expanduser().open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _to_namespace(raw)


def normalize_tts_config(config: SimpleNamespace | None) -> SimpleNamespace:
    if config is None:
        config = SimpleNamespace()

    common_defaults = {
        "enabled": False,
        "backend": "cosyvoice3",
        "prompt_wav": "",
        "prompt_text": "",
        "stream": False,
        "flush_min_units": 12,
        "init_flush_min_units": None,
        "flush_min_units_by_lang": {},
        "default_speaker": "default",
        "speakers": [],
    }
    backend_defaults = {
        "cosyvoice3": {
            "runtime": "subprocess",
            "python": ".cosyvoice-venv/bin/python",
            "model_dir": "checkpoints/cosyvoice3",
            "prompt_duration_seconds": 4.0,
            "japanese_preprocess": "mecab_unidic",
            "instruction_prefix": "You are a helpful assistant.",
        },
        "magictts": {
            "runtime": "inprocess",
            "python": ".venv/bin/python",
            "magictts_dir": "third_party/MAGIC-TTS",
            "magictts_checkpoint": "third_party/MAGIC-TTS/checkpoints/magictts_36k.pt",
            "magictts_mode": "spontaneous",
            "magictts_steps": 32,
            "magictts_cfg_strength": 2.0,
            "magictts_sway_sampling_coef": -1.0,
            "magictts_speed": 1.0,
        },
    }

    common = _namespace_to_dict(getattr(config, "common", SimpleNamespace()))
    flat = _namespace_to_dict(config)
    backend_sections = {
        name: _namespace_to_dict(getattr(config, name, SimpleNamespace()))
        for name in backend_defaults
    }

    values = dict(common_defaults)
    values.update(common)
    for key, value in flat.items():
        if key not in {"common", "cosyvoice3", "magictts"}:
            values[key] = value

    backend = str(values.get("backend", "cosyvoice3")).lower()
    if backend not in backend_defaults:
        raise ValueError(f"Unsupported TTS backend: {backend}")
    flat_backend_values = {
        key: flat[key]
        for key in backend_defaults[backend]
        if key in flat
    }
    values["backend"] = backend
    values.update(backend_defaults[backend])
    values.update(flat_backend_values)
    values.update(backend_sections.get(backend, {}))
    if backend != "cosyvoice3":
        values.pop("prompt_duration_seconds", None)
    if values.get("init_flush_min_units") is not None:
        values["init_flush_min_units"] = int(values["init_flush_min_units"])
        if values["init_flush_min_units"] <= 0:
            raise ValueError(f"TTS init_flush_min_units must be positive, got {values['init_flush_min_units']}.")
    values["flush_min_units_by_lang"] = _normalize_flush_min_units_by_lang_config(
        values.get("flush_min_units_by_lang", {})
    )
    values["speakers"] = _normalize_tts_speakers(values)
    if values.get("default_speaker") not in {speaker.id for speaker in values["speakers"]}:
        values["default_speaker"] = "default"

    return SimpleNamespace(**values)


def _normalize_flush_min_units_by_lang_config(value: object) -> dict[str, int]:
    mapping = _namespace_to_dict(value)
    normalized: dict[str, int] = {}
    for key, raw_units in mapping.items():
        lang = str(key).strip().lower()
        if not lang:
            continue
        units = int(raw_units)
        if units <= 0:
            raise ValueError(f"TTS flush_min_units_by_lang[{lang!r}] must be positive, got {units}.")
        normalized[lang] = units
    return normalized


def _normalize_tts_speakers(values: dict) -> list[SimpleNamespace]:
    raw_entries = values.get("speakers") or []
    speakers: list[SimpleNamespace] = []
    seen: set[str] = set()

    def add_speaker(speaker_id: str, label: str, prompt_wav: str = "", prompt_text: str = "") -> None:
        speaker_id = str(speaker_id).strip()
        if not speaker_id or speaker_id in seen:
            return
        seen.add(speaker_id)
        speakers.append(SimpleNamespace(
            id=speaker_id,
            label=str(label or speaker_id),
            prompt_wav=str(prompt_wav or ""),
            prompt_text=str(prompt_text or ""),
        ))

    if isinstance(raw_entries, list):
        for entry in raw_entries:
            item = _namespace_to_dict(entry)
            add_speaker(
                item.get("id", ""),
                item.get("label", item.get("id", "")),
                item.get("prompt_wav", ""),
                item.get("prompt_text", ""),
            )

    if not speakers:
        legacy_prompt_wav = str(values.get("prompt_wav", "") or "").strip()
        legacy_prompt_text = str(values.get("prompt_text", "") or "").strip()
        if legacy_prompt_wav or legacy_prompt_text:
            add_speaker("configured", "Configured Voice", legacy_prompt_wav, legacy_prompt_text)
            values["default_speaker"] = "configured"
        else:
            add_speaker("default", "Default")
    elif "default" not in seen:
        speakers.insert(0, SimpleNamespace(id="default", label="Default", prompt_wav="", prompt_text=""))

    return speakers


def _namespace_to_dict(value) -> dict:
    if value is None:
        return {}
    if isinstance(value, SimpleNamespace):
        return vars(value).copy()
    if isinstance(value, dict):
        return value.copy()
    return {}


def _to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


async def websocket_handler(
    websocket: ServerConnection,
    processor_pool: SpeechProcessorPool,
    tts_config: SimpleNamespace,
    tts_backend_provider: TTSBackendProvider | None,
) -> None:
    loop = asyncio.get_running_loop()
    client_id = id(websocket)
    LOGGER.info("Client %s connected.", client_id)
    try:
        async with processor_pool.acquire() as speech_processor:
            message_processor = DemoMessageProcessor(client_id, speech_processor)
            tts_coordinator = ClientTTSCoordinator(
                client_id,
                websocket,
                tts_config,
                tts_backend_provider,
            )
            try:
                async for message in websocket:
                    if isinstance(message, bytes):
                        incremental_output = await loop.run_in_executor(
                            None,
                            message_processor.process_speech,
                            message,
                        )
                        prompt_became_ready = tts_coordinator.accept_audio(
                            message,
                            message_processor.sample_rate,
                            message_processor.last_vad_speech_start,
                        )
                        if prompt_became_ready:
                            await tts_coordinator.flush_pending_if_ready()
                        if incremental_output is not None:
                            await websocket.send(message_processor.output_to_json(incremental_output))
                            await tts_coordinator.handle_output(incremental_output)
                    else:
                        await handle_text_message(websocket, message_processor, tts_coordinator, message)
            except websockets.exceptions.ConnectionClosed:
                LOGGER.info("Client %s disconnected.", client_id)
            finally:
                await tts_coordinator.close()
                message_processor.clear()
    except asyncio.TimeoutError:
        LOGGER.warning(
            "No processor available for client %s within %.1f seconds.",
            client_id,
            processor_pool.acquire_timeout,
        )
        try:
            await websocket.send(json.dumps({"server_busy": True}))
            await websocket.close(code=1013, reason="Server busy")
        except websockets.exceptions.ConnectionClosed:
            pass


async def handle_text_message(
    websocket: ServerConnection,
    message_processor: DemoMessageProcessor,
    tts_coordinator: ClientTTSCoordinator,
    message: str,
) -> None:
    try:
        data = json.loads(message)
    except json.JSONDecodeError:
        LOGGER.warning("Ignoring invalid JSON message: %s", message)
        return

    if data.get("end_of_stream"):
        loop = asyncio.get_running_loop()
        incremental_output = await loop.run_in_executor(
            None,
            message_processor.end_of_stream,
        )
        if incremental_output is not None:
            await websocket.send(message_processor.output_to_json(incremental_output))
            await tts_coordinator.handle_output(incremental_output)
        await tts_coordinator.drain()
        await websocket.send(json.dumps({"end_of_processing": True}))
        return

    if data.get("clear_context"):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, message_processor.clear)
        await tts_coordinator.clear()
        await websocket.send(json.dumps({"context_cleared": True}))
        return

    message_processor.process_metadata(data)
    await tts_coordinator.configure(data)


class ConfigHTTPRequestHandler:
    @staticmethod
    def make(web_dir: Path, config_path: Path):
        from http.server import SimpleHTTPRequestHandler

        class Handler(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(web_dir), **kwargs)

            def do_GET(self):
                if self.path.split("?", 1)[0] == "/config.yaml":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/yaml; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(config_path.read_bytes())
                    return
                super().do_GET()

        return Handler


async def run_http_server(web_dir: Path, config_path: Path, host: str, port: int) -> None:
    from http.server import ThreadingHTTPServer

    handler = ConfigHTTPRequestHandler.make(web_dir, config_path)
    server = ThreadingHTTPServer((host, port), handler)
    LOGGER.info("Serving demo UI at http://%s:%s from %s", host, port, web_dir)
    await asyncio.to_thread(server.serve_forever)


def reset_metrics_log_file(metrics_config: SimpleNamespace) -> None:
    if not bool(getattr(metrics_config, "enabled", False)):
        return
    filename = getattr(metrics_config, "filename", None)
    if not filename:
        return
    path = Path(filename).expanduser()
    if not path.is_absolute():
        path = (ROOT_DIR / path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


async def main(args: argparse.Namespace) -> None:
    server_config = load_yaml_config(args.server_config)
    speech_config = load_yaml_config(args.speech_processor_config)
    reset_metrics_log_file(getattr(server_config, "metrics", SimpleNamespace(enabled=False)))
    setup_metrics_logger(getattr(server_config, "metrics", SimpleNamespace(enabled=False)))
    tts_config = normalize_tts_config(getattr(server_config, "tts", None))
    tts_backend_provider = (
        TTSBackendProvider(tts_config, ROOT_DIR)
        if bool(getattr(tts_config, "enabled", False))
        else None
    )

    pool_size = int(getattr(server_config, "pool_size", 1))
    acquire_timeout = float(getattr(server_config, "acquire_timeout", 30))
    LOGGER.info("Loading speech processor: %s", speech_config.type)
    start_time = time.time()
    processor_pool = SpeechProcessorPool(speech_config, pool_size, acquire_timeout)
    METRICS_LOGGER.info(json.dumps({"model_loading_time": time.time() - start_time}))

    if tts_backend_provider is not None:
        await tts_backend_provider.warmup()

    ws_host = str(getattr(server_config, "ws_hostname", getattr(server_config, "hostname", "localhost")))
    ws_port = int(getattr(server_config, "ws_port", getattr(server_config, "port", 8080)))
    http_host = str(getattr(server_config, "http_hostname", getattr(server_config, "hostname", "localhost")))
    http_port = int(getattr(server_config, "http_port", 7860))
    web_dir = Path(getattr(server_config, "web_directory", DEFAULT_WEB_DIR)).expanduser()
    if not web_dir.is_absolute():
        web_dir = (ROOT_DIR / web_dir).resolve()

    handler = functools.partial(
        websocket_handler,
        processor_pool=processor_pool,
        tts_config=tts_config,
        tts_backend_provider=tts_backend_provider,
    )
    LOGGER.info("Serving websocket at ws://%s:%s", ws_host, ws_port)
    try:
        async with serve(handler, ws_host, ws_port, ping_timeout=None):
            await asyncio.gather(
                run_http_server(web_dir, args.server_config, http_host, http_port),
                asyncio.Future(),
            )
    finally:
        if tts_backend_provider is not None:
            tts_backend_provider.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("swiftst_demo_server")
    parser.add_argument(
        "--server-config",
        type=Path,
        default=DEMO_DIR / "config" / "server.yaml",
    )
    parser.add_argument(
        "--speech-processor-config",
        type=Path,
        default=DEMO_DIR / "config" / "simulsense_vad.yaml",
    )
    return parser.parse_args()


def cli_main() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    asyncio.run(main(parse_args()))


if __name__ == "__main__":
    cli_main()
