from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def _load_jsonl_by_index(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[int(row["index"])] = row
    return rows


def _load_instances(path: Path) -> dict[int, dict[str, Any]]:
    return _load_jsonl_by_index(path)


def _token_positions(tokens: list[str], *, x0: float, x1: float) -> list[float]:
    if len(tokens) == 1:
        return [(x0 + x1) / 2]
    step = (x1 - x0) / max(len(tokens) - 1, 1)
    return [x0 + i * step for i in range(len(tokens))]


def _text(x: float, y: float, value: str, *, size: int = 14, anchor: str = "middle", rotate: float | None = None) -> str:
    transform = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}"'
        f' font-family="Arial, Helvetica, sans-serif"{transform}>{html.escape(value)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, *, color: str) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"'
        f' stroke="{color}" stroke-width="1.5" stroke-opacity="0.55" />'
    )


def _draw_panel(
    *,
    y0: float,
    width: float,
    label: str,
    source_tokens: list[str],
    target_tokens: list[str],
    alignments: list[list[int]],
    mono: float,
    nli: float | None,
    comet: float | None,
    color: str,
) -> list[str]:
    left = 70.0
    right = width - 40.0
    source_y = y0 + 90.0
    target_y = y0 + 240.0
    source_x = _token_positions(source_tokens, x0=left, x1=right)
    target_x = _token_positions(target_tokens, x0=left, x1=right)
    lines: list[str] = []

    metric_parts = [f"mono={mono:.3f}"]
    if nli is not None:
        metric_parts.append(f"NLI P->R={nli:.3f}")
    if comet is not None:
        metric_parts.append(f"COMET={comet:.3f}")
    lines.append(_text(left, y0 + 30, f"{label} ({', '.join(metric_parts)})", size=18, anchor="start"))
    lines.append(f'<line x1="{left:.1f}" y1="{source_y:.1f}" x2="{right:.1f}" y2="{source_y:.1f}" stroke="#9ca3af" />')
    lines.append(f'<line x1="{left:.1f}" y1="{target_y:.1f}" x2="{right:.1f}" y2="{target_y:.1f}" stroke="#9ca3af" />')
    lines.append(_text(18, source_y + 5, "src", size=13, anchor="start"))
    lines.append(_text(18, target_y + 5, "tgt", size=13, anchor="start"))

    for src_idx, tgt_idx in alignments:
        if src_idx < len(source_x) and tgt_idx < len(target_x):
            lines.append(_line(source_x[src_idx], source_y + 8, target_x[tgt_idx], target_y - 8, color=color))

    for i, token in enumerate(source_tokens):
        lines.append(f'<circle cx="{source_x[i]:.1f}" cy="{source_y:.1f}" r="3.2" fill="#111827" />')
        lines.append(_text(source_x[i], source_y - 12, token, size=12, rotate=-35))

    for i, token in enumerate(target_tokens):
        lines.append(f'<circle cx="{target_x[i]:.1f}" cy="{target_y:.1f}" r="3.2" fill="#111827" />')
        lines.append(_text(target_x[i], target_y + 26, token, size=12, rotate=-35))

    return lines


def _write_svg(
    path: Path,
    *,
    lang_pair: str,
    index: int,
    source: str,
    reference: str,
    prediction: str,
    alignment_row: dict[str, Any],
    score_row: dict[str, Any],
    nli_row: dict[str, Any] | None,
    comet: float | None,
) -> None:
    width = 1500.0
    height = 680.0
    source_tokens = alignment_row["source_tokens"]
    ref_tokens = alignment_row["ref_tokens"]
    pred_tokens = alignment_row["pred_tokens"]
    nli_pred_to_ref = nli_row.get("nli_pred_to_ref") if nli_row else None
    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        '<rect width="100%" height="100%" fill="white" />',
        _text(40, 34, f"{lang_pair} example index {index}: limited-context output is more monotonic", size=22, anchor="start"),
        _text(40, 62, f"Source: {source}", size=13, anchor="start"),
        _text(40, 82, f"Reference: {reference}", size=13, anchor="start"),
        _text(40, 102, f"Chunk 1 prediction: {prediction}", size=13, anchor="start"),
    ]
    elements.extend(
        _draw_panel(
            y0=120,
            width=width,
            label="Reference",
            source_tokens=source_tokens,
            target_tokens=ref_tokens,
            alignments=alignment_row["ref_alignments"],
            mono=float(score_row["mono_ref"]),
            nli=None,
            comet=None,
            color="#ef4444",
        )
    )
    elements.extend(
        _draw_panel(
            y0=390,
            width=width,
            label="Chunk 1 prediction",
            source_tokens=source_tokens,
            target_tokens=pred_tokens,
            alignments=alignment_row["pred_alignments"],
            mono=float(score_row["mono_pred"]),
            nli=float(nli_pred_to_ref) if nli_pred_to_ref is not None else None,
            comet=comet,
            color="#2563eb",
        )
    )
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot en-ja monotonicity alignment examples as SVG.")
    parser.add_argument("--output-dir", default="exp_results/simuleval_results/figures", type=Path)
    parser.add_argument("--lang-pair", default="en-ja")
    parser.add_argument("--setting-dir", default="exp_results/simuleval_results/en-ja/naive-prefix/1.0", type=Path)
    parser.add_argument("--source-text", default="data/acl6060_src_text.txt", type=Path)
    parser.add_argument("--indices", nargs="+", default=["58", "337"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    instances = _load_instances(args.setting_dir / "instances.log")
    alignments = _load_jsonl_by_index(args.setting_dir / "monotonicity_alignments.jsonl")
    mono_scores = _load_jsonl_by_index(args.setting_dir / "monotonicity_scores.jsonl")
    nli_scores = _load_jsonl_by_index(args.setting_dir / "nli_scores.jsonl")
    source_texts = args.source_text.read_text(encoding="utf-8").splitlines()

    comet_by_index: dict[int, float] = {}
    metrics_path = args.setting_dir / "metrics.tsv"
    if metrics_path.exists():
        import csv

        with metrics_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row_number, row in enumerate(reader):
                index = int(row["index"]) if row.get("index") else row_number
                if row.get("COMET"):
                    comet_by_index[index] = float(row["COMET"])

    for raw_index in args.indices:
        index = int(raw_index)
        out_path = args.output_dir / f"{args.lang_pair}_alignment_idx{index}.svg"
        _write_svg(
            out_path,
            lang_pair=args.lang_pair,
            index=index,
            source=source_texts[index],
            reference=str(instances[index]["reference"]),
            prediction=str(instances[index]["prediction"]),
            alignment_row=alignments[index],
            score_row=mono_scores[index],
            nli_row=nli_scores.get(index),
            comet=comet_by_index.get(index),
        )
        print(out_path)


if __name__ == "__main__":
    main()
