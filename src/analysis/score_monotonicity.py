from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.common import json_ready, load_instances, mean_valid, resolve_source_texts, update_scores_json
from rl_post.monotonicity import (
    DEFAULT_AWESOME_ALIGN_COMMAND,
    _load_spacy_tokenizer,
    _run_awesome_align,
    spearman_from_alignments,
    tokenize,
)


def _lang_from_pair(pair: str, side: int) -> str:
    parts = pair.split("-")
    if len(parts) >= 2:
        return parts[side]
    return "xx"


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
