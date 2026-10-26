from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.common import json_ready, load_instances, mean_valid, resolve_source_texts, update_scores_json


DEFAULT_AWESOME_ALIGN_COMMAND = "awesome-align --data_file {input} --output_file {output} --model_name_or_path bert-base-multilingual-cased --tokenizer_name bert-base-multilingual-cased --extraction softmax"


def _lang_from_pair(pair: str, side: int) -> str:
    parts = pair.split("-")
    if len(parts) >= 2:
        return parts[side]
    return "xx"


def _spacy_lang(lang: str) -> str:
    return {
        "zh-cn": "zh",
        "zh-tw": "zh",
    }.get(lang.lower(), lang.lower())


def _load_spacy_tokenizer(model_or_lang: str):
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError("score_monotonicity.py requires spaCy. Install it with `uv add spacy`.") from exc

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
    env_source_dir = os.environ.get("SIMPOTRANS_AWESOME_ALIGN_DIR")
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
        "Awesome Align executable was not found on PATH, and the SimPOTrans "
        f"submodule fallback was not available. Searched: {searched}. "
        "Run `git submodule update --init --recursive`, install awesome-align, "
        "or set SIMPOTRANS_AWESOME_ALIGN_DIR/--awesome-align-command."
    )


def _run_awesome_align(command_template: str, pairs: list[tuple[list[str], list[str]]]) -> list[list[tuple[int, int]]]:
    with tempfile.TemporaryDirectory(prefix="simpotrans-align-") as tmp_dir:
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


def _write_alignment_records(
    path: Path,
    *,
    indices: list[int],
    source_tokens: list[list[str]],
    pred_tokens: list[list[str]],
    ref_tokens: list[list[str]],
    pred_alignments: list[list[tuple[int, int]]],
    ref_alignments: list[list[tuple[int, int]]],
) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in zip(
            indices,
            source_tokens,
            pred_tokens,
            ref_tokens,
            pred_alignments,
            ref_alignments,
            strict=True,
        ):
            index, src, pred, ref, pred_align, ref_align = row
            f.write(
                json.dumps(
                    {
                        "index": index,
                        "source_tokens": src,
                        "pred_tokens": pred,
                        "ref_tokens": ref,
                        "pred_alignments": pred_align,
                        "ref_alignments": ref_align,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _write_sentence_score_records(
    path: Path,
    *,
    indices: list[int],
    mono_pred: list[float | None],
    mono_ref: list[float | None],
) -> None:
    with path.open("w", encoding="utf-8") as f:
        for index, pred_score, ref_score in zip(indices, mono_pred, mono_ref, strict=True):
            f.write(
                json.dumps(
                    {
                        "index": index,
                        "mono_pred": json_ready(pred_score),
                        "mono_ref": json_ready(ref_score),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Awesome Align monotonicity scores for SimulEval output.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eval-data", required=True, type=Path)
    parser.add_argument("--root-path", required=True, type=Path)
    parser.add_argument("--source-text", type=Path)
    parser.add_argument("--src-spacy-model")
    parser.add_argument("--tgt-spacy-model")
    parser.add_argument("--awesome-align-command", default=DEFAULT_AWESOME_ALIGN_COMMAND)
    parser.add_argument("--alignments-output", default="monotonicity_alignments.jsonl")
    parser.add_argument("--sentence-scores-output", default="monotonicity_scores.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json-output", default="scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    instances = load_instances(args.output, limit=args.limit)
    if not instances:
        raise ValueError(f"No instances found under {args.output}")

    pair_name = args.eval_data.parent.name
    src_model = args.src_spacy_model or _lang_from_pair(pair_name, 0)
    tgt_model = args.tgt_spacy_model or _lang_from_pair(pair_name, 1)
    src_nlp = _load_spacy_tokenizer(src_model)
    tgt_nlp = _load_spacy_tokenizer(tgt_model)

    sources = resolve_source_texts(
        root_path=args.root_path,
        eval_data_path=args.eval_data,
        source_text_path=args.source_text,
        expected_len=len(instances),
        limit=args.limit,
    )
    predictions = [str(row.get("prediction", "")) for row in instances]
    references = [str(row.get("reference", "")) for row in instances]
    indices = [int(row.get("index", i)) for i, row in enumerate(instances)]

    source_tokens = [tokenize(text, src_nlp) for text in sources]
    pred_tokens = [tokenize(text, tgt_nlp) for text in predictions]
    ref_tokens = [tokenize(text, tgt_nlp) for text in references]

    pred_alignments = _run_awesome_align(args.awesome_align_command, list(zip(source_tokens, pred_tokens, strict=True)))
    ref_alignments = _run_awesome_align(args.awesome_align_command, list(zip(source_tokens, ref_tokens, strict=True)))

    mono_pred = [spearman_from_alignments(alignments) for alignments in pred_alignments]
    mono_ref = [spearman_from_alignments(alignments) for alignments in ref_alignments]

    alignments_output = Path(args.alignments_output)
    if not alignments_output.is_absolute():
        alignments_output = args.output / alignments_output
    _write_alignment_records(
        alignments_output,
        indices=indices,
        source_tokens=source_tokens,
        pred_tokens=pred_tokens,
        ref_tokens=ref_tokens,
        pred_alignments=pred_alignments,
        ref_alignments=ref_alignments,
    )

    sentence_scores_output = Path(args.sentence_scores_output)
    if not sentence_scores_output.is_absolute():
        sentence_scores_output = args.output / sentence_scores_output
    _write_sentence_score_records(
        sentence_scores_output,
        indices=indices,
        mono_pred=mono_pred,
        mono_ref=mono_ref,
    )

    payload = update_scores_json(
        args.output,
        {
            "mono_pred_mean": mean_valid(mono_pred),
            "mono_ref_mean": mean_valid(mono_ref),
        },
        json_name=args.json_output,
    )
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
