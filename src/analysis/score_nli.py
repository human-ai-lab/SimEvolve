from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from analysis.common import json_ready, load_instances, mean_valid, update_scores_json


DEFAULT_NLI_MODEL = "joeddav/xlm-roberta-large-xnli"


def _resolve_device(device: str | None):
    import torch

    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


LABEL_NAMES = ("contradiction", "neutral", "entailment")


def _label_indices(id2label: dict[int, str]) -> dict[str, int]:
    indices: dict[str, int] = {}
    for index, label in id2label.items():
        normalized = label.lower()
        for name in LABEL_NAMES:
            if name in normalized:
                indices[name] = int(index)
                break
    missing = [name for name in LABEL_NAMES if name not in indices]
    if missing:
        raise ValueError(f"Could not find NLI label(s) {missing} in model labels: {id2label}")
    return indices


def _argmax_label(scores: dict[str, float]) -> str:
    return max(LABEL_NAMES, key=lambda label: scores[label])


def _class_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    counts = {label: 0 for label in LABEL_NAMES}
    for row in rows:
        label = str(row["label"])
        if label not in counts:
            raise ValueError(f"Unexpected NLI label: {label}")
        counts[label] += 1
    return counts


class NliScorer:
    def __init__(self, model_name: str, *, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = _resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        id2label = {int(key): value for key, value in self.model.config.id2label.items()}
        self.label_indices = _label_indices(id2label)

    def score(self, premises: list[str], hypotheses: list[str], *, batch_size: int) -> list[dict[str, object]]:
        if len(premises) != len(hypotheses):
            raise ValueError("NLI premises and hypotheses must have the same length.")

        rows: list[dict[str, object]] = []
        with self.torch.no_grad():
            for start in range(0, len(premises), batch_size):
                batch_premises = premises[start : start + batch_size]
                batch_hypotheses = hypotheses[start : start + batch_size]
                inputs = self.tokenizer(
                    batch_premises,
                    batch_hypotheses,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                logits = self.model(**inputs).logits
                probabilities = self.torch.softmax(logits, dim=-1).detach().cpu().tolist()
                for probs in probabilities:
                    scores = {
                        label: float(probs[self.label_indices[label]])
                        for label in LABEL_NAMES
                    }
                    rows.append({**scores, "label": _argmax_label(scores)})
        return rows


def _write_sentence_score_records(
    path: Path,
    *,
    indices: list[int],
    ref_to_pred: list[dict[str, object]],
    pred_to_ref: list[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8") as f:
        for index, ref_scores, pred_scores in zip(indices, ref_to_pred, pred_to_ref, strict=True):
            f.write(
                json.dumps(
                    {
                        "index": index,
                        "nli_ref_to_pred": json_ready(ref_scores["entailment"]),
                        "nli_pred_to_ref": json_ready(pred_scores["entailment"]),
                        "nli_ref_to_pred_label": ref_scores["label"],
                        "nli_pred_to_ref_label": pred_scores["label"],
                        "nli_ref_to_pred_probs": {
                            label: json_ready(ref_scores[label]) for label in LABEL_NAMES
                        },
                        "nli_pred_to_ref_probs": {
                            label: json_ready(pred_scores[label]) for label in LABEL_NAMES
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute bidirectional XNLI entailment scores for SimulEval output.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_NLI_MODEL)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sentence-scores-output", default="nli_scores.jsonl")
    parser.add_argument("--json-output", default="scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    instances = load_instances(args.output, limit=args.limit)
    if not instances:
        raise ValueError(f"No instances found under {args.output}")

    references = [str(row.get("reference", "")) for row in instances]
    predictions = [str(row.get("prediction", "")) for row in instances]
    indices = [int(row.get("index", i)) for i, row in enumerate(instances)]

    scorer = NliScorer(args.model, device=args.device)
    ref_to_pred = scorer.score(references, predictions, batch_size=args.batch_size)
    pred_to_ref = scorer.score(predictions, references, batch_size=args.batch_size)

    sentence_scores_output = Path(args.sentence_scores_output)
    if not sentence_scores_output.is_absolute():
        sentence_scores_output = args.output / sentence_scores_output
    _write_sentence_score_records(
        sentence_scores_output,
        indices=indices,
        ref_to_pred=ref_to_pred,
        pred_to_ref=pred_to_ref,
    )

    ref_entailment = [float(row["entailment"]) for row in ref_to_pred]
    pred_entailment = [float(row["entailment"]) for row in pred_to_ref]
    ref_counts = _class_counts(ref_to_pred)
    pred_counts = _class_counts(pred_to_ref)

    payload = update_scores_json(
        args.output,
        {
            "nli_ref_to_pred_mean": mean_valid(ref_entailment),
            "nli_pred_to_ref_mean": mean_valid(pred_entailment),
            "nli_ref_to_pred_contradiction_count": ref_counts["contradiction"],
            "nli_ref_to_pred_neutral_count": ref_counts["neutral"],
            "nli_ref_to_pred_entailment_count": ref_counts["entailment"],
            "nli_pred_to_ref_contradiction_count": pred_counts["contradiction"],
            "nli_pred_to_ref_neutral_count": pred_counts["neutral"],
            "nli_pred_to_ref_entailment_count": pred_counts["entailment"],
        },
        json_name=args.json_output,
    )
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
