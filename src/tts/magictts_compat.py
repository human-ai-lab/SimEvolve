from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def load_audio_with_soundfile(path: str | Path):
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = np.ascontiguousarray(audio.T)
    return torch.from_numpy(audio), int(sample_rate)


def save_audio_with_soundfile(path: str | Path, audio: torch.Tensor, sample_rate: int, *args, **kwargs) -> None:
    del args, kwargs
    wav = audio.detach().cpu().float().numpy()
    if wav.ndim == 2:
        wav = wav[0] if wav.shape[0] == 1 else wav.T
    wav = np.clip(wav, -1.0, 1.0)
    sf.write(str(path), wav, int(sample_rate), subtype="PCM_16")


def load_audio_24k_mono(path: str | Path, *, sample_rate: int = 24000, hop_length: int | None = None):
    audio, source_sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)
    if int(source_sample_rate) != int(sample_rate):
        import librosa

        audio = librosa.resample(
            audio[:, 0],
            orig_sr=int(source_sample_rate),
            target_sr=int(sample_rate),
        )[:, None]
    tensor = torch.from_numpy(np.ascontiguousarray(audio.T))
    if hop_length is None:
        return tensor, int(sample_rate)
    frames = float(tensor.shape[-1]) / float(hop_length)
    return tensor, frames


def patch_magictts_audio_io() -> None:
    import torchaudio

    torchaudio.load = load_audio_with_soundfile
    torchaudio.save = save_audio_with_soundfile

    try:
        import f5_tts.infer.utils_infer as utils_infer
    except ImportError:
        return
    utils_infer.torchaudio.load = load_audio_with_soundfile
    utils_infer.torchaudio.save = save_audio_with_soundfile
