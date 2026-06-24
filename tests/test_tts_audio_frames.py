from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.server import encode_tts_audio_frames


def _wav_bytes(sample_rate: int, samples: np.ndarray) -> bytes:
    handle = io.BytesIO()
    wavfile.write(handle, sample_rate, samples)
    return handle.getvalue()


def _unpack_frame(frame: bytes) -> tuple[dict, bytes]:
    header_length = int.from_bytes(frame[:4], "little")
    header_end = 4 + header_length
    header = json.loads(frame[4:header_end].decode("utf-8"))
    return header, frame[header_end:]


def test_tts_wav_bytes_are_split_into_pcm16_frames() -> None:
    sample_rate = 24000
    samples = np.arange(int(sample_rate * 0.45), dtype=np.int16)

    frames = encode_tts_audio_frames(
        _wav_bytes(sample_rate, samples),
        text="hello",
        sequence_id=7,
        frame_ms=200,
    )

    assert len(frames) == 3
    payload_lengths = []
    for index, frame in enumerate(frames):
        header, payload = _unpack_frame(frame)
        payload_lengths.append(len(payload))
        assert header["type"] == "tts_audio_frame"
        assert header["version"] == 1
        assert header["sample_rate"] == sample_rate
        assert header["channels"] == 1
        assert header["encoding"] == "pcm_s16le"
        assert header["sequence_id"] == 7
        assert header["frame_index"] == index
        assert header["text"] == "hello"
        assert header["frame_ms"] == 200
        assert header["is_final"] is (index == len(frames) - 1)

    assert payload_lengths == [9600, 9600, 2400]


def test_tts_audio_frame_header_length_is_parseable() -> None:
    sample_rate = 16000
    samples = np.zeros(int(sample_rate * 0.25), dtype=np.int16)

    frame = encode_tts_audio_frames(
        _wav_bytes(sample_rate, samples),
        text="中文",
        sequence_id=3,
        frame_ms=200,
    )[0]

    header_length = int.from_bytes(frame[:4], "little")
    header = json.loads(frame[4:4 + header_length].decode("utf-8"))
    payload = frame[4 + header_length:]

    assert header["text"] == "中文"
    assert header["sequence_id"] == 3
    assert len(payload) == sample_rate * 200 // 1000 * 2


def test_shorter_than_frame_duration_still_sends_one_final_frame() -> None:
    sample_rate = 24000
    samples = np.ones(int(sample_rate * 0.05), dtype=np.int16)

    frames = encode_tts_audio_frames(
        _wav_bytes(sample_rate, samples),
        text="short",
        sequence_id=1,
        frame_ms=200,
    )

    assert len(frames) == 1
    header, payload = _unpack_frame(frames[0])
    assert header["frame_index"] == 0
    assert header["is_final"] is True
    assert len(payload) == len(samples) * 2
