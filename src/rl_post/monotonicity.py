"""Tokenization, word alignment, and monotonicity scoring used by RL training."""
from __future__ import annotations

import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable


DEFAULT_AWESOME_ALIGN_COMMAND = "awesome-align --data_file {input} --output_file {output} --model_name_or_path bert-base-multilingual-cased --tokenizer_name bert-base-multilingual-cased --extraction softmax"


def _spacy_lang(lang: str) -> str:
    return {
        "zh-cn": "zh",
        "zh-tw": "zh",
    }.get(lang.lower(), lang.lower())


def _load_spacy_tokenizer(model_or_lang: str):
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError("Monotonicity scoring requires spaCy. Install it with `uv add spacy`.") from exc

    try:
        return spacy.load(model_or_lang)
    except OSError:
        return spacy.blank(_spacy_lang(model_or_lang))


def tokenize(text: str, nlp) -> list[str]:
    return [token.text for token in nlp.tokenizer(text) if not token.is_space]


def _average_ranks(values: list[int]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for position in range(i, j):
            ranks[order[position]] = rank
        i = j
    return ranks


def spearman_from_alignments(alignments: Iterable[tuple[int, int]]) -> float | None:
    pairs = list(alignments)
    if len(pairs) < 2:
        return None

    src = [pair[0] for pair in pairs]
    tgt = [pair[1] for pair in pairs]
    src_ranks = _average_ranks(src)
    tgt_ranks = _average_ranks(tgt)
    src_mean = sum(src_ranks) / len(src_ranks)
    tgt_mean = sum(tgt_ranks) / len(tgt_ranks)
    numerator = sum((x - src_mean) * (y - tgt_mean) for x, y in zip(src_ranks, tgt_ranks, strict=True))
    src_den = math.sqrt(sum((x - src_mean) ** 2 for x in src_ranks))
    tgt_den = math.sqrt(sum((y - tgt_mean) ** 2 for y in tgt_ranks))
    if src_den == 0.0 or tgt_den == 0.0:
        return None
    return numerator / (src_den * tgt_den)


def parse_alignment_line(line: str) -> list[tuple[int, int]]:
    alignments: list[tuple[int, int]] = []
    for item in line.strip().split():
        if "-" not in item:
            continue
        left, right = item.split("-", 1)
        try:
            alignments.append((int(left), int(right)))
        except ValueError:
            continue
    return alignments


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_awesome_align_args(args: list[str]) -> tuple[list[str], dict[str, str] | None]:
    if not args:
        raise RuntimeError("Awesome Align command is empty.")

    executable = args[0]
    if executable != "awesome-align" or shutil.which(executable) is not None:
        return args, None

    candidates = []
    env_source_dir = os.environ.get("SIMEVOLVE_AWESOME_ALIGN_DIR") or os.environ.get("SIMPOTRANS_AWESOME_ALIGN_DIR")
    if env_source_dir:
        candidates.append(Path(env_source_dir))
    candidates.extend([
        Path.cwd() / "third_party" / "awesome-align",
        _repo_root() / "third_party" / "awesome-align",
    ])

    for source_dir in candidates:
        source_dir = source_dir.resolve()
        if (source_dir / "awesome_align" / "run_align.py").is_file():
            env = os.environ.copy()
            pythonpath = env.get("PYTHONPATH")
            env["PYTHONPATH"] = str(source_dir) if not pythonpath else f"{source_dir}{os.pathsep}{pythonpath}"
            return [sys.executable, "-m", "awesome_align.run_align", *args[1:]], env

    searched = ", ".join(str(path) for path in candidates)
    raise RuntimeError(
        "Awesome Align executable was not found on PATH, and the SimEvolve "
        f"submodule fallback was not available. Searched: {searched}. "
        "Fetch the third-party sources, install awesome-align, "
        "or set SIMEVOLVE_AWESOME_ALIGN_DIR/--awesome-align-command."
    )


def _run_awesome_align(command_template: str, pairs: list[tuple[list[str], list[str]]]) -> list[list[tuple[int, int]]]:
    with tempfile.TemporaryDirectory(prefix="simevolve-align-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / "align_input.txt"
        output_path = tmp_path / "align_output.txt"
        input_text = "\n".join(f"{' '.join(src)} ||| {' '.join(tgt)}" for src, tgt in pairs) + "\n"
        input_path.write_text(input_text, encoding="utf-8")

        if "{input}" in command_template or "{output}" in command_template:
            command = command_template.format(input=str(input_path), output=str(output_path))
            args = shlex.split(command)
        else:
            args = shlex.split(command_template) + [str(input_path), str(output_path)]

        args, env = _resolve_awesome_align_args(args)
        try:
            result = subprocess.run(args, text=True, capture_output=True, check=False, env=env)
        except FileNotFoundError as exc:
            command = " ".join(shlex.quote(arg) for arg in args)
            raise RuntimeError(
                "Awesome Align command could not be executed. "
                f"command: {command}. Install awesome-align, initialize the "
                "awesome-align submodule, or override --awesome-align-command."
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                "Awesome Align command failed.\n"
                f"command: {' '.join(shlex.quote(arg) for arg in args)}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )

        if output_path.exists():
            lines = output_path.read_text(encoding="utf-8").splitlines()
        else:
            lines = [line for line in result.stdout.splitlines() if line.strip()]

    while len(lines) > len(pairs) and lines[-1].strip() == "":
        lines.pop()

    if len(lines) != len(pairs):
        raise RuntimeError(f"Awesome Align returned {len(lines)} alignment line(s) for {len(pairs)} pair(s).")
    return [parse_alignment_line(line) for line in lines]
