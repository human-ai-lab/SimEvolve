from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import websockets
import yaml
from websockets.asyncio.server import ServerConnection, serve

from simulstream.metrics.logger import METRICS_LOGGER, setup_metrics_logger
from simulstream.server.speech_processors import SAMPLE_RATE, build_speech_processor
from simulstream.server.speech_processors.incremental_output import (
    IncrementalOutput,
    merge_incremental_outputs,
)


LOGGER = logging.getLogger("swiftst.demo")
ROOT_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_WEB_DIR = DEMO_DIR / "web"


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

    def process_speech(self, speech_data: bytes) -> IncrementalOutput | None:
        if self.first_audio_wall_time is None and speech_data:
            self.first_audio_wall_time = time.time()
            self._log_latency_checkpoint("first_audio_received")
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
        return bool(output and (output.new_string or output.deleted_string or getattr(output, "segment_end", False)))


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


def _to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


async def websocket_handler(
    websocket: ServerConnection,
    processor_pool: SpeechProcessorPool,
) -> None:
    loop = asyncio.get_running_loop()
    client_id = id(websocket)
    LOGGER.info("Client %s connected.", client_id)
    try:
        async with processor_pool.acquire() as speech_processor:
            message_processor = DemoMessageProcessor(client_id, speech_processor)
            try:
                async for message in websocket:
                    if isinstance(message, bytes):
                        incremental_output = await loop.run_in_executor(
                            None,
                            message_processor.process_speech,
                            message,
                        )
                        if incremental_output is not None:
                            await websocket.send(message_processor.output_to_json(incremental_output))
                    else:
                        await handle_text_message(websocket, message_processor, message)
            except websockets.exceptions.ConnectionClosed:
                LOGGER.info("Client %s disconnected.", client_id)
            finally:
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
        await websocket.send(json.dumps({"end_of_processing": True}))
        return

    if data.get("clear_context"):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, message_processor.clear)
        await websocket.send(json.dumps({"context_cleared": True}))
        return

    message_processor.process_metadata(data)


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


async def main(args: argparse.Namespace) -> None:
    server_config = load_yaml_config(args.server_config)
    speech_config = load_yaml_config(args.speech_processor_config)
    setup_metrics_logger(getattr(server_config, "metrics", SimpleNamespace(enabled=False)))

    pool_size = int(getattr(server_config, "pool_size", 1))
    acquire_timeout = float(getattr(server_config, "acquire_timeout", 30))
    LOGGER.info("Loading speech processor: %s", speech_config.type)
    start_time = time.time()
    processor_pool = SpeechProcessorPool(speech_config, pool_size, acquire_timeout)
    METRICS_LOGGER.info(json.dumps({"model_loading_time": time.time() - start_time}))

    ws_host = str(getattr(server_config, "ws_hostname", getattr(server_config, "hostname", "localhost")))
    ws_port = int(getattr(server_config, "ws_port", getattr(server_config, "port", 8080)))
    http_host = str(getattr(server_config, "http_hostname", getattr(server_config, "hostname", "localhost")))
    http_port = int(getattr(server_config, "http_port", 7860))
    web_dir = Path(getattr(server_config, "web_directory", DEFAULT_WEB_DIR)).expanduser()
    if not web_dir.is_absolute():
        web_dir = (ROOT_DIR / web_dir).resolve()

    handler = functools.partial(websocket_handler, processor_pool=processor_pool)
    LOGGER.info("Serving websocket at ws://%s:%s", ws_host, ws_port)
    async with serve(handler, ws_host, ws_port, ping_timeout=None):
        await asyncio.gather(
            run_http_server(web_dir, args.server_config, http_host, http_port),
            asyncio.Future(),
        )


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
