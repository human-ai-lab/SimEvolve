#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
COSYVOICE_PYTHON = ROOT_DIR / ".cosyvoice-venv" / "bin" / "python"
REEXEC_ENV = "SIMEVOLVE_COSYVOICE_SAMPLE_REEXEC"


def ensure_cosyvoice_python() -> None:
    if os.environ.get(REEXEC_ENV) == "1" or not COSYVOICE_PYTHON.exists():
        return
    env = os.environ.copy()
    env[REEXEC_ENV] = "1"
    os.execve(str(COSYVOICE_PYTHON), [str(COSYVOICE_PYTHON), *sys.argv], env)


ensure_cosyvoice_python()

COSYVOICE_DIR = ROOT_DIR / "third_party" / "CosyVoice"
MATCHA_DIR = COSYVOICE_DIR / "third_party" / "Matcha-TTS"

# Match CosyVoice/example.py before importing AutoModel.
sys.path.append(str(MATCHA_DIR))
sys.path.append(str(COSYVOICE_DIR))


TTS_TEXT = "八百标兵奔北坡，北坡炮兵并排跑，炮兵怕把标兵碰，标兵怕碰炮兵炮。"
RTF_SHORT_TEXT = "你好。"
RTF_LONG_TEXT = (
    "总统贾汉尼亚，董事会成员，全体教职员工、家长和学生们，"
    "最重要的是，卡内基梅隆大学二零二六届毕业生们，"
    "今天是一个充满希望和欢乐的日子，也是梦想成真的时刻。"
)
RTF_LENGTH_TEXT_SEED = (
    "八百标兵奔北坡，北坡炮兵并排跑，炮兵怕把标兵碰，标兵怕碰炮兵炮。"
    "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。"
    "今天是一个充满希望和欢乐的日子，也是梦想成真的时刻。"
)
PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>能不能考虑和原神联动一下，拯救一下原神的热度。"
PROMPT_WAV = "src/tts/prompt/Taffy.wav"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the CosyVoice3 zero-shot sample and input-length RTF benchmark.",
    )
    parser.add_argument("--model-dir", default="checkpoints/cosyvoice3")
    parser.add_argument("--output-dir", type=Path, default=Path("tests/cosyvoice3_samples"))
    parser.add_argument(
        "--torchaudio-save",
        action="store_true",
        help="Use torchaudio.save exactly like CosyVoice/example.py. Defaults to soundfile because torchcodec is broken in this environment.",
    )
    parser.add_argument(
        "--no-load-wav-patch",
        action="store_true",
        help="Disable the soundfile load_wav compatibility patch and use CosyVoice exactly as installed.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cuda",
        help="Device mode for the sample run. Defaults to CUDA; use cpu only as a slow compatibility fallback.",
    )
    parser.add_argument(
        "--rtf-repeats",
        type=int,
        default=3,
        help="Number of measured RTF runs for each short/long text. Use 0 to skip RTF benchmarking.",
    )
    parser.add_argument(
        "--rtf-warmup",
        type=int,
        default=1,
        help="Number of warmup runs before measured RTF runs for each text.",
    )
    parser.add_argument(
        "--rtf-stream",
        action="store_true",
        help="Measure RTF with CosyVoice stream=True. Defaults to stream=False.",
    )
    parser.add_argument(
        "--rtf-lengths",
        default="2,8,16,32,64,128",
        help="Comma-separated target character lengths for input-length timing. Use empty string to keep only built-in short/long cases.",
    )
    parser.add_argument(
        "--rtf-include-short-long",
        action="store_true",
        help="Also measure the legacy built-in short/long RTF cases.",
    )
    parser.add_argument(
        "--no-rtf-save-audio",
        action="store_true",
        help="Do not write wav files for measured RTF benchmark runs.",
    )
    return parser.parse_args()


def resolve_path(path: Path | str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (ROOT_DIR / resolved).resolve()
    return resolved


def install_soundfile_load_wav_patch() -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    import cosyvoice.cli.frontend as frontend_module
    import cosyvoice.utils.file_utils as file_utils

    def load_wav_with_soundfile(wav, target_sr, min_sr=16000):
        speech, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
        if sample_rate < min_sr:
            raise AssertionError(f"wav sample rate {sample_rate} must be greater than {target_sr}")
        speech = speech.mean(axis=1)
        if sample_rate != target_sr:
            speech = librosa.resample(
                speech,
                orig_sr=int(sample_rate),
                target_sr=int(target_sr),
            )
        return torch.from_numpy(np.asarray(speech, dtype=np.float32)).unsqueeze(0)

    file_utils.load_wav = load_wav_with_soundfile
    frontend_module.load_wav = load_wav_with_soundfile


def save_wav(path: Path, speech, sample_rate: int, torchaudio_save: bool) -> None:
    if torchaudio_save:
        import torchaudio

        torchaudio.save(str(path), speech, sample_rate)
        return

    import numpy as np
    import soundfile as sf

    waveform = speech.detach().cpu().float().numpy()
    if waveform.ndim == 2:
        if waveform.shape[0] == 1:
            waveform = waveform[0]
        else:
            waveform = waveform.T
    waveform = np.clip(waveform, -1.0, 1.0)
    sf.write(path, waveform, sample_rate, subtype="PCM_16")


def speech_duration_seconds(speech, sample_rate: int) -> float:
    samples = speech.detach().cpu()
    if samples.ndim == 1:
        num_samples = samples.shape[0]
    elif samples.ndim == 2:
        num_samples = samples.shape[-1]
    else:
        num_samples = samples.numel()
    return float(num_samples) / float(sample_rate)


def combine_speech_chunks(chunks: list[dict]):
    import torch

    speeches = [chunk["tts_speech"] for chunk in chunks]
    if not speeches:
        return None
    if len(speeches) == 1:
        return speeches[0]
    return torch.cat(speeches, dim=-1)


def run_zero_shot_once(cosyvoice, text: str, prompt_text: str, prompt_wav: str, stream: bool):
    chunks = []
    start = time.perf_counter()
    first_chunk_seconds = None
    for chunk in cosyvoice.inference_zero_shot(text, prompt_text, prompt_wav, stream=stream):
        if first_chunk_seconds is None:
            first_chunk_seconds = time.perf_counter() - start
        chunks.append(chunk)
    elapsed = time.perf_counter() - start
    return chunks, elapsed, first_chunk_seconds


def measure_rtf_case(
    cosyvoice,
    *,
    name: str,
    text: str,
    prompt_text: str,
    prompt_wav: str,
    stream: bool,
    repeats: int,
    warmup: int,
    output_dir: Path,
    torchaudio_save: bool,
    save_audio: bool,
):
    for _ in range(max(0, warmup)):
        run_zero_shot_once(cosyvoice, text, prompt_text, prompt_wav, stream)

    rows = []
    for run_index in range(max(0, repeats)):
        chunks, elapsed, first_chunk_seconds = run_zero_shot_once(cosyvoice, text, prompt_text, prompt_wav, stream)
        audio_seconds = sum(
            speech_duration_seconds(chunk["tts_speech"], cosyvoice.sample_rate)
            for chunk in chunks
        )
        rtf = elapsed / audio_seconds if audio_seconds > 0 else float("inf")
        audio_path = None
        if save_audio:
            speech = combine_speech_chunks(chunks)
            if speech is not None:
                audio_dir = output_dir / "rtf_wavs"
                audio_dir.mkdir(parents=True, exist_ok=True)
                audio_path_obj = audio_dir / f"{name}_run_{run_index:02d}.wav"
                save_wav(audio_path_obj, speech, cosyvoice.sample_rate, torchaudio_save)
                audio_path = str(audio_path_obj.relative_to(output_dir))
        rows.append({
            "case": name,
            "run": run_index,
            "stream": stream,
            "text_chars": len(text),
            "text_bytes": len(text.encode("utf-8")),
            "chunks": len(chunks),
            "first_chunk_seconds": first_chunk_seconds,
            "elapsed_seconds": elapsed,
            "audio_seconds": audio_seconds,
            "rtf": rtf,
            "audio_path": audio_path,
        })
    return rows


def summarize_rtf(rows: list[dict]) -> dict:
    elapsed = sum(row["elapsed_seconds"] for row in rows)
    audio = sum(row["audio_seconds"] for row in rows)
    rtfs = [row["rtf"] for row in rows]
    return {
        "runs": len(rows),
        "elapsed_seconds": elapsed,
        "audio_seconds": audio,
        "weighted_rtf": elapsed / audio if audio > 0 else float("inf"),
        "mean_rtf": sum(rtfs) / len(rtfs) if rtfs else float("inf"),
        "min_rtf": min(rtfs) if rtfs else float("inf"),
        "max_rtf": max(rtfs) if rtfs else float("inf"),
    }


def parse_rtf_lengths(value: str) -> list[int]:
    if not value.strip():
        return []
    lengths = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        length = int(raw)
        if length <= 0:
            raise ValueError(f"RTF length must be positive: {length}")
        lengths.append(length)
    return lengths


def make_length_text(length: int) -> str:
    repeated = (RTF_LENGTH_TEXT_SEED * ((length // len(RTF_LENGTH_TEXT_SEED)) + 1))[:length]
    return repeated.rstrip("，、；：") or RTF_LENGTH_TEXT_SEED[:length]


def build_rtf_cases(lengths: list[int], include_short_long: bool) -> list[tuple[str, str]]:
    cases = [(f"chars_{length:04d}", make_length_text(length)) for length in lengths]
    if include_short_long or not cases:
        cases.extend((("short", RTF_SHORT_TEXT), ("long", RTF_LONG_TEXT)))
    return cases


def write_rtf_results(output_dir: Path, rows: list[dict]) -> None:
    jsonl_path = output_dir / "rtf_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {jsonl_path}", flush=True)


def run_rtf_benchmark(
    cosyvoice,
    output_dir: Path,
    repeats: int,
    warmup: int,
    stream: bool,
    lengths: list[int],
    include_short_long: bool,
    torchaudio_save: bool,
    save_audio: bool,
) -> None:
    if repeats <= 0:
        return
    cases = build_rtf_cases(lengths, include_short_long)
    print(
        f"Running RTF benchmark: repeats={repeats}, warmup={warmup}, stream={stream}, cases={len(cases)}",
        flush=True,
    )
    all_rows = []
    for name, text in cases:
        rows = measure_rtf_case(
            cosyvoice,
            name=name,
            text=text,
            prompt_text=PROMPT_TEXT,
            prompt_wav=str(PROMPT_WAV),
            stream=stream,
            repeats=repeats,
            warmup=warmup,
            output_dir=output_dir,
            torchaudio_save=torchaudio_save,
            save_audio=save_audio,
        )
        all_rows.extend(rows)
        summary = summarize_rtf(rows)
        print(
            "RTF {name}: weighted={weighted:.3f}, mean={mean:.3f}, "
            "audio={audio:.3f}s, elapsed={elapsed:.3f}s, chars={chars}, runs={runs}".format(
                name=name,
                weighted=summary["weighted_rtf"],
                mean=summary["mean_rtf"],
                audio=summary["audio_seconds"],
                elapsed=summary["elapsed_seconds"],
                chars=len(text),
                runs=summary["runs"],
            ),
            flush=True,
        )

    write_rtf_results(output_dir, all_rows)


def configure_runtime(device: str) -> None:
    os.environ.setdefault("NUMBA_LOG_LEVEL", "WARNING")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main() -> None:
    args = parse_args()
    configure_runtime(args.device)
    model_dir = resolve_path(args.model_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from cosyvoice.cli.cosyvoice import AutoModel

    print(f"Loading CosyVoice3 model from {model_dir}", flush=True)
    cosyvoice = AutoModel(model_dir=str(model_dir))
    if not args.no_load_wav_patch:
        install_soundfile_load_wav_patch()

    print("Calling official CosyVoice3 zero-shot example:", flush=True)
    print(f"  arg1 tts_text    = {TTS_TEXT}", flush=True)
    print(f"  arg2 prompt_text = {PROMPT_TEXT}", flush=True)
    print(f"  arg3 prompt_wav  = {PROMPT_WAV}", flush=True)

    rows = []
    for i, j in enumerate(
        cosyvoice.inference_zero_shot(
            TTS_TEXT,
            PROMPT_TEXT,
            str(PROMPT_WAV),
            stream=False,
        )
    ):
        path = output_dir / f"zero_shot_{i}.wav"
        save_wav(path, j["tts_speech"], cosyvoice.sample_rate, args.torchaudio_save)
        rows.append(path)
        print(f"Wrote {path} ({cosyvoice.sample_rate} Hz)", flush=True)

    if not rows:
        raise RuntimeError("CosyVoice3 returned no audio for the official zero-shot sample.")

    run_rtf_benchmark(
        cosyvoice,
        output_dir,
        repeats=args.rtf_repeats,
        warmup=args.rtf_warmup,
        stream=args.rtf_stream,
        lengths=parse_rtf_lengths(args.rtf_lengths),
        include_short_long=args.rtf_include_short_long,
        torchaudio_save=args.torchaudio_save,
        save_audio=not args.no_rtf_save_audio,
    )


if __name__ == "__main__":
    main()
