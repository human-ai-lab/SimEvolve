#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
MAGICTTS_DIR = ROOT_DIR / "MAGIC-TTS"
RUN_MAGICTTS = MAGICTTS_DIR / "inference" / "run_magictts.py"
REEXEC_ENV = "SWIFTST_MAGICTTS_SAMPLE_REEXEC"

ZH_TEXT_SEED = "前方路口左转请注意安全保持车距缓慢通过今天阳光很好我们继续向前行驶"
EN_WORD_SEED = (
    "after the meeting please review the budget carefully before sending the final notes "
    "to the team because everyone needs clear timing for the next project update"
).split()


def default_magictts_python() -> Path | None:
    configured = os.environ.get("SWIFTST_MAGICTTS_PYTHON")
    if configured:
        return Path(configured)
    for candidate in (
        ROOT_DIR / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            return candidate
    return None


def ensure_magictts_python() -> None:
    magictts_python = default_magictts_python()
    if os.environ.get(REEXEC_ENV) == "1" or magictts_python is None or not magictts_python.exists():
        return
    env = os.environ.copy()
    env[REEXEC_ENV] = "1"
    os.execve(str(magictts_python), [str(magictts_python), *sys.argv], env)


ensure_magictts_python()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MAGIC-TTS bilingual RTF benchmarks for spontaneous and duration-controlled inputs.",
    )
    parser.add_argument("--checkpoint", default="MAGIC-TTS/checkpoints/magictts_36k.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("tests/magictts_samples"))
    parser.add_argument(
        "--languages",
        default="zh,en",
        help="Comma-separated languages to benchmark. Supported values: zh,en.",
    )
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cfg-strength", type=float, default=2.0)
    parser.add_argument("--sway-sampling-coef", type=float, default=-1.0)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cuda",
        help="Device mode for the sample run. MAGIC-TTS auto-selects internally; cpu hides CUDA.",
    )
    parser.add_argument(
        "--rtf-lengths",
        default="4,8,12,16,32",
        help="Comma-separated input lengths. Chinese uses visible characters; English uses words.",
    )
    parser.add_argument(
        "--duration-controls",
        default="120,170,300",
        help="Comma-separated duration-control values in milliseconds. Spontaneous is always included.",
    )
    parser.add_argument(
        "--rtf-repeats",
        type=int,
        default=3,
        help="Number of measured RTF runs for each language/condition/length. Use 0 to skip benchmarking.",
    )
    parser.add_argument(
        "--rtf-warmup",
        type=int,
        default=1,
        help="Number of warmup runs before measured RTF runs for each language/condition/length.",
    )
    parser.add_argument(
        "--no-rtf-save-audio",
        action="store_true",
        help="Do not copy measured benchmark wav files into rtf_wavs/.",
    )
    return parser.parse_args()


def parse_comma_ints(value: str, *, name: str, allowed: set[int] | None = None) -> list[int]:
    parsed = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        item = int(raw)
        if item <= 0:
            raise ValueError(f"{name} values must be positive: {item}")
        if allowed is not None and item not in allowed:
            raise ValueError(f"unsupported {name} value: {item}")
        parsed.append(item)
    if not parsed:
        raise ValueError(f"at least one {name} value is required")
    return parsed


def parse_languages(value: str) -> list[str]:
    languages = []
    for raw in value.split(","):
        lang = raw.strip()
        if not lang:
            continue
        if lang not in {"zh", "en"}:
            raise ValueError(f"unsupported language: {lang}")
        languages.append(lang)
    if not languages:
        raise ValueError("at least one language is required")
    return languages


def resolve_path(path: Path | str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (ROOT_DIR / resolved).resolve()
    return resolved


def configure_runtime(device: str) -> None:
    os.environ.setdefault("NUMBA_LOG_LEVEL", "WARNING")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-cache")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(MAGICTTS_DIR), str(MAGICTTS_DIR / "vendor" / "f5tts_duration_ft")]
    existing = env.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def audio_duration_seconds(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def load_audio_24k_mono(path: Path, *, sample_rate: int, hop_length: int):
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    audio, source_sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)
    if int(source_sample_rate) != sample_rate:
        audio = librosa.resample(
            audio[:, 0],
            orig_sr=int(source_sample_rate),
            target_sr=sample_rate,
        )[:, None]
    audio = np.ascontiguousarray(audio.T)
    tensor = torch.from_numpy(audio)
    frames = float(tensor.shape[-1]) / float(hop_length)
    return tensor, frames


class MagicTTSInProcessRunner:
    def __init__(
        self,
        *,
        checkpoint: Path,
        output_dir: Path,
        steps: int,
        cfg_strength: float,
        sway_sampling_coef: float,
    ) -> None:
        self.checkpoint = checkpoint
        self.output_dir = output_dir
        self.steps = steps
        self.cfg_strength = cfg_strength
        self.sway_sampling_coef = sway_sampling_coef
        self._spontaneous = None
        self._controlled = None
        self._prompt_text: dict[str, str] = {}
        self._prompt_audio_path: dict[str, Path] = {}
        self._prompt_audio_tensor = {}
        self._prompt_frames: dict[str, float] = {}
        self._prefix_context: dict[str, dict] = {}

    def _ensure_imports(self) -> None:
        paths = [
            str(MAGICTTS_DIR),
            str(MAGICTTS_DIR / "inference"),
            str(MAGICTTS_DIR / "vendor" / "f5tts_duration_ft"),
        ]
        for item in reversed(paths):
            if item not in sys.path:
                sys.path.insert(0, item)

    def _default_assets(self, language: str) -> tuple[Path, str]:
        self._ensure_imports()
        from run_magictts import get_default_prompt_assets

        assets = get_default_prompt_assets(language)
        prompt_audio = Path(assets["audio"]).resolve()
        prompt_text = Path(assets["text"]).read_text(encoding="utf-8").strip()
        return prompt_audio, prompt_text

    def _load_spontaneous(self):
        if self._spontaneous is not None:
            return self._spontaneous
        self._ensure_imports()
        import torch
        from f5_tts.infer.utils_infer import load_vocoder
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text
        from run_spontaneous_demo import DEFAULT_TOKENIZER_PATH
        from run_spontaneous_demo import DEFAULT_VOCODER_PATH
        from run_spontaneous_demo import build_model
        from run_spontaneous_demo import load_training_checkpoint

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_model(DEFAULT_TOKENIZER_PATH)
        load_training_checkpoint(model, str(self.checkpoint))
        model.eval().to(device)
        vocoder = load_vocoder(
            vocoder_name="vocos",
            is_local=True,
            local_path=DEFAULT_VOCODER_PATH,
            device=device,
        )
        self._spontaneous = {
            "device": device,
            "model": model,
            "vocoder": vocoder,
            "preprocess_ref_audio_text": preprocess_ref_audio_text,
        }
        return self._spontaneous

    def _load_controlled(self):
        if self._controlled is not None:
            return self._controlled
        self._ensure_imports()
        import torch
        from f5_tts.infer.utils_infer import load_vocoder
        from ttrack_edit_synthesize import DEFAULT_PRETRAINED_CKPT
        from ttrack_edit_synthesize import DEFAULT_TOKENIZER_PATH
        from ttrack_edit_synthesize import DEFAULT_VOCODER_PATH
        from ttrack_edit_synthesize import TARGET_SAMPLE_RATE
        from ttrack_edit_synthesize import build_model
        from ttrack_edit_synthesize import HOP_LENGTH
        from ttrack_edit_synthesize import load_pretrained_base
        from ttrack_edit_synthesize import load_training_checkpoint
        from ttrack_edit_synthesize import save_audio

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_model(DEFAULT_TOKENIZER_PATH)
        if self.checkpoint.exists():
            load_training_checkpoint(model, str(self.checkpoint))
        else:
            load_pretrained_base(model, DEFAULT_PRETRAINED_CKPT)
        model.eval().to(device)
        vocoder = load_vocoder(
            vocoder_name="vocos",
            is_local=True,
            local_path=DEFAULT_VOCODER_PATH,
            device=device,
        )
        self._controlled = {
            "device": device,
            "model": model,
            "vocoder": vocoder,
            "save_audio": save_audio,
            "sample_rate": TARGET_SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
        }
        return self._controlled

    def _spontaneous_prompt(self, language: str):
        state = self._load_spontaneous()
        key = f"spontaneous:{language}"
        if key not in self._prompt_audio_tensor:
            prompt_audio, prompt_text = self._default_assets(language)
            self._prompt_audio_path[language] = prompt_audio
            self._prompt_text[language] = prompt_text
            self._prompt_audio_tensor[key] = state["preprocess_ref_audio_text"](
                str(prompt_audio),
                prompt_text,
                device=state["device"],
            )
        return self._prompt_audio_tensor[key]

    def _controlled_prompt(self, language: str):
        state = self._load_controlled()
        key = f"controlled:{language}"
        if key not in self._prompt_audio_tensor:
            prompt_audio, prompt_text = self._default_assets(language)
            self._prompt_audio_path[language] = prompt_audio
            self._prompt_text[language] = prompt_text
            audio, frames = load_audio_24k_mono(
                prompt_audio,
                sample_rate=state["sample_rate"],
                hop_length=state["hop_length"],
            )
            self._prompt_audio_tensor[key] = audio
            self._prompt_frames[language] = frames
        return self._prompt_audio_tensor[key]

    def _prefix_context_for_language(self, language: str) -> dict:
        if language in self._prefix_context:
            return self._prefix_context[language]
        self._ensure_imports()
        from run_magictts import maybe_load_builtin_prompt_prefix_context
        prompt_audio, prompt_text = self._default_assets(language)
        cache_dir = self.output_dir / "prompt_cache" / language
        cache_dir.mkdir(parents=True, exist_ok=True)
        prefix_context = maybe_load_builtin_prompt_prefix_context(
            prompt_audio=prompt_audio,
            prompt_text=prompt_text,
            prompt_language=language,
            output_dir=cache_dir,
        )
        if prefix_context is None:
            from release_utils import build_prompt_prefix_context
            prefix_context = build_prompt_prefix_context(
                prompt_audio=prompt_audio,
                prompt_text=prompt_text,
                prompt_language=language,
                output_dir=cache_dir,
                prompt_id=None,
                mfa_jobs=8,
                keep_mfa_workdir=False,
            )
        self._prefix_context[language] = prefix_context
        return prefix_context

    def run_spontaneous(self, *, language: str, target_text: str, output_dir: Path) -> tuple[Path, float, float]:
        self._ensure_imports()
        import soundfile as sf
        import torch
        from f5_tts.infer.utils_infer import infer_process

        state = self._load_spontaneous()
        prompt_audio, prompt_text = self._spontaneous_prompt(language)
        output_dir.mkdir(parents=True, exist_ok=True)
        started_at = time.perf_counter()
        with torch.inference_mode():
            wav, sample_rate, _spect = infer_process(
                prompt_audio,
                prompt_text,
                target_text,
                state["model"],
                state["vocoder"],
                mel_spec_type="vocos",
                nfe_step=self.steps,
                cfg_strength=self.cfg_strength,
                sway_sampling_coef=self.sway_sampling_coef,
                speed=1.0,
                device=state["device"],
            )
        generation_elapsed = time.perf_counter() - started_at
        wav_path = output_dir / "gen_target_only.wav"
        sf.write(str(wav_path), wav, sample_rate)
        return wav_path, generation_elapsed, generation_elapsed

    def run_controlled(self, *, language: str, target_text: str, plain_text: str, output_dir: Path) -> tuple[Path, float, float]:
        self._ensure_imports()
        import torch
        from release_utils import build_track_from_preset

        state = self._load_controlled()
        output_dir.mkdir(parents=True, exist_ok=True)
        prompt_audio = self._controlled_prompt(language)
        prompt_frames = self._prompt_frames[language]
        prompt_samples = min(
            prompt_audio.shape[-1],
            int(round(prompt_frames * state["hop_length"])),
        )
        prompt_audio = prompt_audio[:, :prompt_samples]
        prefix_context = self._prefix_context_for_language(language)
        variant = {
            "slug": "controlled_inline",
            "text": plain_text,
            "seed": None,
            "notes": "Controlled by inline duration markers in benchmark target text.",
            "duration_ms": {},
            "pause_ms": {},
        }
        # Reuse run_magictts inline parsing so duplicate characters/words map to the expected token keys.
        from run_magictts import parse_inline_target_text
        inline_control = parse_inline_target_text(target_text, language)
        variant["duration_ms"] = inline_control["duration_ms"]
        variant["pause_ms"] = inline_control["pause_ms"]
        track = build_track_from_preset(
            prefix_context=prefix_context,
            variant=variant,
            content_ms=inline_control["default_content_ms"],
            punct_ms=50.0,
        )
        text_tokens = track["text_tokens"]
        edited_token_durations = track["edited_token_durations"]
        total_frames = int(track["edited_total_frames"])
        token_durations = torch.tensor(edited_token_durations, dtype=torch.float32, device=state["device"]).unsqueeze(0)
        started_at = time.perf_counter()
        with torch.inference_mode():
            generated_audio, _ = state["model"].sample(
                cond=prompt_audio.to(state["device"]),
                text=[text_tokens],
                duration=total_frames,
                steps=self.steps,
                cfg_strength=self.cfg_strength,
                sway_sampling_coef=self.sway_sampling_coef,
                token_durations=token_durations,
                seed=None,
                vocoder=state["vocoder"].decode,
                preserve_cond_audio_in_output=True,
            )
        generation_elapsed = time.perf_counter() - started_at
        generated_audio = generated_audio.to(torch.float32).cpu()
        target_only_audio = generated_audio[:, prompt_samples:] if prompt_samples < generated_audio.shape[-1] else generated_audio
        wav_path = output_dir / "gen_target_only.wav"
        state["save_audio"](wav_path, target_only_audio, state["sample_rate"])
        return wav_path, generation_elapsed, generation_elapsed

    def run_case(self, *, case: dict, output_dir: Path) -> tuple[Path, float, float | None]:
        if case["condition"] == "spontaneous":
            return self.run_spontaneous(
                language=case["language"],
                target_text=case["target_text"],
                output_dir=output_dir,
            )
        return self.run_controlled(
            language=case["language"],
            target_text=case["target_text"],
            plain_text=case["plain_text"],
            output_dir=output_dir,
        )

def make_plain_text(language: str, length: int) -> str:
    if language == "zh":
        repeats = (length // len(ZH_TEXT_SEED)) + 1
        return (ZH_TEXT_SEED * repeats)[:length]
    repeats = (length // len(EN_WORD_SEED)) + 1
    return " ".join((EN_WORD_SEED * repeats)[:length])


def make_duration_text(language: str, plain_text: str, duration_ms: int) -> str:
    if language == "zh":
        return "".join(f"{char}{{{duration_ms}}}" for char in plain_text)
    return " ".join(f"{word}{{{duration_ms}}}" for word in plain_text.split())


def build_cases(languages: list[str], lengths: list[int], duration_controls: list[int]) -> list[dict]:
    cases = []
    for language in languages:
        unit = "chars" if language == "zh" else "words"
        for length in lengths:
            plain_text = make_plain_text(language, length)
            cases.append(
                {
                    "language": language,
                    "condition": "spontaneous",
                    "duration_ms": None,
                    "case": f"{language}_spontaneous_len_{length:04d}",
                    "input_length": length,
                    "input_length_unit": unit,
                    "plain_text": plain_text,
                    "target_text": plain_text,
                }
            )
            for duration_ms in duration_controls:
                cases.append(
                    {
                        "language": language,
                        "condition": f"duration_{duration_ms}ms",
                        "duration_ms": duration_ms,
                        "case": f"{language}_duration_{duration_ms}ms_len_{length:04d}",
                        "input_length": length,
                        "input_length_unit": unit,
                        "plain_text": plain_text,
                        "target_text": make_duration_text(language, plain_text, duration_ms),
                    }
                )
    return cases


def copy_benchmark_wav(src: Path, output_dir: Path, case_name: str, run_index: int, save_audio: bool) -> str | None:
    if not save_audio:
        return None
    dst_dir = output_dir / "rtf_wavs"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{case_name}_run_{run_index:02d}.wav"
    shutil.copyfile(src, dst)
    return str(dst.relative_to(output_dir))


def measure_case(
    *,
    case: dict,
    runner: MagicTTSInProcessRunner,
    output_dir: Path,
    repeats: int,
    warmup: int,
    save_audio: bool,
) -> list[dict]:
    work_dir = output_dir / "rtf_runs"
    for index in range(max(0, warmup)):
        runner.run_case(
            case=case,
            output_dir=work_dir / f"{case['case']}_warmup_{index}",
        )

    rows = []
    for run_index in range(max(0, repeats)):
        wav, elapsed, generation_elapsed = runner.run_case(
            case=case,
            output_dir=work_dir / f"{case['case']}_run_{run_index:02d}",
        )
        audio_seconds = audio_duration_seconds(wav)
        rtf = elapsed / audio_seconds if audio_seconds > 0 else float("inf")
        generation_rtf = (
            generation_elapsed / audio_seconds
            if generation_elapsed is not None and audio_seconds > 0
            else None
        )
        rows.append(
            {
                "language": case["language"],
                "condition": case["condition"],
                "duration_ms": case["duration_ms"],
                "case": case["case"],
                "run": run_index,
                "input_length": case["input_length"],
                "input_length_unit": case["input_length_unit"],
                "plain_text": case["plain_text"],
                "target_text": case["target_text"],
                "elapsed_seconds": elapsed,
                "generation_elapsed_seconds": generation_elapsed,
                "audio_seconds": audio_seconds,
                "rtf": rtf,
                "generation_rtf": generation_rtf,
                "wav": copy_benchmark_wav(wav, output_dir, case["case"], run_index, save_audio),
            }
        )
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


def write_jsonl(output_dir: Path, rows: list[dict]) -> Path:
    result_path = output_dir / "rtf_results.jsonl"
    with result_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return result_path


def run_rtf_benchmark(
    *,
    checkpoint: Path,
    output_dir: Path,
    languages: list[str],
    lengths: list[int],
    duration_controls: list[int],
    steps: int,
    cfg_strength: float,
    sway_sampling_coef: float,
    repeats: int,
    warmup: int,
    save_audio: bool,
) -> None:
    if repeats <= 0:
        return
    cases = build_cases(languages, lengths, duration_controls)
    print(
        "Running RTF benchmark: languages={languages}, lengths={lengths}, "
        "duration_controls={duration_controls}, repeats={repeats}, warmup={warmup}".format(
            languages=",".join(languages),
            lengths=",".join(str(length) for length in lengths),
            duration_controls=",".join(str(duration) for duration in duration_controls),
            repeats=repeats,
            warmup=warmup,
        ),
        flush=True,
    )

    runner = MagicTTSInProcessRunner(
        checkpoint=checkpoint,
        output_dir=output_dir,
        steps=steps,
        cfg_strength=cfg_strength,
        sway_sampling_coef=sway_sampling_coef,
    )
    all_rows = []
    for case in cases:
        rows = measure_case(
            case=case,
            runner=runner,
            output_dir=output_dir,
            repeats=repeats,
            warmup=warmup,
            save_audio=save_audio,
        )
        all_rows.extend(rows)
        summary = summarize_rtf(rows)
        print(
            "RTF {case}: weighted={weighted:.3f}, mean={mean:.3f}, "
            "audio={audio:.3f}s, elapsed={elapsed:.3f}s, runs={runs}".format(
                case=case["case"],
                weighted=summary["weighted_rtf"],
                mean=summary["mean_rtf"],
                audio=summary["audio_seconds"],
                elapsed=summary["elapsed_seconds"],
                runs=summary["runs"],
            ),
            flush=True,
        )

    result_path = write_jsonl(output_dir, all_rows)
    print(f"Wrote {result_path}", flush=True)


def main() -> None:
    args = parse_args()
    configure_runtime(args.device)
    checkpoint = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not RUN_MAGICTTS.exists():
        raise FileNotFoundError(f"MAGIC-TTS runner not found: {RUN_MAGICTTS}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"MAGIC-TTS checkpoint not found: {checkpoint}")

    languages = parse_languages(args.languages)
    lengths = parse_comma_ints(args.rtf_lengths, name="rtf length")
    duration_controls = parse_comma_ints(args.duration_controls, name="duration control")

    print(f"Loading MAGIC-TTS checkpoint through {RUN_MAGICTTS}", flush=True)
    print(f"  checkpoint        = {checkpoint}", flush=True)
    print(f"  languages         = {','.join(languages)}", flush=True)
    print(f"  input_lengths     = {','.join(str(length) for length in lengths)}", flush=True)
    print(f"  duration_controls = {','.join(str(duration) for duration in duration_controls)}", flush=True)

    run_rtf_benchmark(
        checkpoint=checkpoint,
        output_dir=output_dir,
        languages=languages,
        lengths=lengths,
        duration_controls=duration_controls,
        steps=args.steps,
        cfg_strength=args.cfg_strength,
        sway_sampling_coef=args.sway_sampling_coef,
        repeats=args.rtf_repeats,
        warmup=args.rtf_warmup,
        save_audio=not args.no_rtf_save_audio,
    )


if __name__ == "__main__":
    main()
