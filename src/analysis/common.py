from __future__ import annotations

import csv
import json
import math
import numbers
from pathlib import Path
from typing import Any


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def load_instances(output_dir: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    instances_path = output_dir / "instances.log"
    if not instances_path.exists():
        raise FileNotFoundError(f"Missing instances log: {instances_path}")

    instances: list[dict[str, Any]] = []
    with instances_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                instances.append(json.loads(line))

    instances = sorted(instances, key=lambda row: int(row.get("index", len(instances))))
    if limit is not None:
        instances = instances[:limit]
    return instances


def _load_tsv_src_text(path: Path) -> list[str] | None:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None or "src_text" not in reader.fieldnames:
            return None
        return [row["src_text"] for row in reader]


def find_source_text_path(root_path: Path, eval_data_path: Path) -> Path | None:
    for name in (
        "source_text.txt",
        "src_text.txt",
        "source_segments.txt",
        "src_segments.txt",
    ):
        candidate = eval_data_path / name
        if candidate.exists():
            return candidate

    if eval_data_path.name == "simul_eval_acl":
        candidate = root_path / "data" / "acl6060_src_text.txt"
        if candidate.exists():
            return candidate

    for candidate in sorted(eval_data_path.glob("*.tsv")):
        if _load_tsv_src_text(candidate) is not None:
            return candidate

    return None


def load_source_texts(path: Path, expected_len: int, *, limit: int | None = None) -> list[str]:
    if path.suffix == ".tsv":
        source_texts = _load_tsv_src_text(path)
        if source_texts is None:
            raise ValueError(f"Source TSV does not contain a src_text column: {path}")
    else:
        source_texts = read_lines(path)

    if len(source_texts) < expected_len:
        raise ValueError(
            f"Source text count mismatch for {path}: expected at least {expected_len}, got {len(source_texts)}"
        )

    source_texts = source_texts[:expected_len]
    if limit is not None:
        source_texts = source_texts[:limit]
    return source_texts


def resolve_source_texts(
    *,
    root_path: Path,
    eval_data_path: Path,
    source_text_path: Path | None,
    expected_len: int,
    limit: int | None = None,
) -> list[str]:
    path = source_text_path or find_source_text_path(root_path, eval_data_path)
    if path is None:
        raise FileNotFoundError(
            f"Could not find source transcripts under {eval_data_path}. Pass --source-text explicitly."
        )
    return load_source_texts(path, expected_len, limit=limit)


def json_ready(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Number):
        if not math.isfinite(float(value)):
            return None
        return round(float(value), 6)
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    return value


def mean_valid(values: list[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not valid:
        return None
    return sum(valid) / len(valid)


def update_scores_json(output_dir: Path, scores: dict[str, Any], *, json_name: str = "scores.json") -> dict[str, Any]:
    scores_path = output_dir / json_name
    if scores_path.exists():
        payload = json.loads(scores_path.read_text(encoding="utf-8") or "{}")
    else:
        payload = {}
    payload.update({key: json_ready(value) for key, value in scores.items()})
    scores_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload
