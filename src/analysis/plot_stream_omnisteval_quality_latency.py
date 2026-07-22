#!/usr/bin/env python3
"""Plot OmniSTEval quality-latency comparisons for stream results.

The script scans result directories like:

  exp_results/stream_results/en-zh/<policy>/<setting>/omnisteval_longform/scores.tsv

and plots quality against LongYAAL and LongLAAL for both CU and CA variants. By
default it writes separate PDF files for COMET, BLEU, and MetricX-24 under the
experiment root.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("exp_results/stream_results/en-zh")
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT
SCORES_RELATIVE_PATH = Path("omnisteval_longform/scores.tsv")
QUALITY_METRICS = ["COMET", "BLEU", "MetricX-24"]
LATENCY_METRICS = ["LongYAAL (CU)", "LongYAAL (CA)", "LongLAAL (CU)", "LongLAAL (CA)"]

QUALITY_Y_LIMITS = {
    "COMET": (0.45, 0.90),
    "BLEU": (0.0, 50.0),
    "MetricX-24": (-10.0, -2.5),
}

POLICY_ORDER = [
    "SimulSense",
    "InfiniSST",
    "HPO",
    "SimPOTrans",
]

SPECIAL_POLICY_COLORS = {
    "SimPOTrans": "#C95F61",  # deep pastel red
    "Fixed (SimPOTrans)": "#C95F61",  # deep pastel red
    "IntrinSST": "#C95F61",  # deep pastel red
    "Simul-RL": "#C95F61",  # deep pastel red
    "SimulSense (SimPOTrans)": "#5B8FCB",  # deep pastel blue
    "SimulSense": "#5B8FCB",  # deep pastel blue
}

PASTEL_FALLBACK_COLORS = [
    "#6EAD7E",  # green
    "#9A78B8",  # purple
    "#D08A5B",  # orange
    "#5DA8A5",  # teal
    "#B989B0",  # mauve
    "#B8A35F",  # olive
    "#7E8F9E",  # slate
    "#8C7A6B",  # taupe
]

POLICY_MARKERS = {
    "SimPOTrans": "*",
    "Fixed (Base)": "o",
    "Fixed (Base-RL)": "s",
    "Fixed (SimPOTrans)": "^",
    "SimulSense (SimPOTrans)": "D",
}

FALLBACK_MARKERS = ["^", "v", "P", "X", "h", "o", "s", "D"]


def color_for_policy(policy: str, all_policies: list[str]) -> str:
    if policy in SPECIAL_POLICY_COLORS:
        return SPECIAL_POLICY_COLORS[policy]
    fallback_policies = [name for name in all_policies if name not in SPECIAL_POLICY_COLORS]
    return PASTEL_FALLBACK_COLORS[fallback_policies.index(policy) % len(PASTEL_FALLBACK_COLORS)]


def marker_for_policy(policy: str, fallback_index: int) -> str:
    return POLICY_MARKERS.get(policy, FALLBACK_MARKERS[fallback_index % len(FALLBACK_MARKERS)])


@dataclass(frozen=True)
class ResultPoint:
    policy: str
    setting: str
    source_path: Path
    scores: dict[str, float]


def warn(message: str) -> None:
    print(f"[WARN] {message}", file=sys.stderr)


def is_number(value: object) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def natural_key(text: str) -> list[object]:
    return [float(part) if is_number(part) else part.lower() for part in re.split(r"([0-9]+(?:\.[0-9]+)?)", text)]


def read_scores(path: Path) -> dict[str, float]:
    scores: dict[str, float] = {}
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames == ["metric", "value"]:
            for row in reader:
                metric = (row.get("metric") or "").strip()
                value = (row.get("value") or "").strip()
                if metric and is_number(value):
                    scores[metric] = float(value)
            return scores

        for row in reader:
            for metric, value in row.items():
                if metric and is_number(value):
                    scores[metric.strip()] = float(value)
            break
    return scores


def iter_score_paths(root: Path) -> Iterable[Path]:
    yield from sorted(root.glob(f"*/*/{SCORES_RELATIVE_PATH}"), key=lambda path: natural_key(str(path)))


def collect_points(root: Path, qualities: list[str], latencies: list[str]) -> list[ResultPoint]:
    points: list[ResultPoint] = []
    required = set(qualities) | set(latencies)
    for scores_path in iter_score_paths(root):
        try:
            relative = scores_path.relative_to(root)
        except ValueError:
            relative = scores_path
        if len(relative.parts) < 4:
            warn(f"Skipping unexpected score path: {scores_path}")
            continue
        policy, setting = relative.parts[0], relative.parts[1]
        scores = read_scores(scores_path)
        missing = sorted(metric for metric in required if metric not in scores)
        if missing:
            warn(f"Skipping {scores_path} missing metrics: {', '.join(missing)}")
            continue
        points.append(ResultPoint(policy=policy, setting=setting, source_path=scores_path, scores=scores))
    return points


def policy_priority(policy: str) -> tuple[int, str]:
    if policy in POLICY_ORDER:
        return (POLICY_ORDER.index(policy), policy)
    return (80, policy)


def display_policy(policy: str) -> str:
    if policy == "SimPOTrans":
        return "Proposed SimPOTrans"
    return policy


def quality_label(metric: str) -> str:
    if metric.upper() == "COMET":
        return "COMET"
    if metric == "MetricX-24":
        return "MetricX"
    return metric


def plot_quality(points: list[ResultPoint], quality: str, latency: str, output_dir: Path) -> Path:
    language_pair = next(
        (part for part in reversed(output_dir.parts) if re.fullmatch(r"[a-z]{2}-[a-z]{2}", part)),
        "en-zh",
    )
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.labelsize": 18,
            "axes.titlesize": 15,
            "legend.fontsize": 10,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "figure.dpi": 140,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    policies = sorted({point.policy for point in points}, key=policy_priority)

    fallback_index = 0
    for policy in policies:
        policy_points = sorted(
            [point for point in points if point.policy == policy],
            key=lambda point: (point.scores[latency], natural_key(point.setting)),
        )
        if not policy_points:
            continue

        color = color_for_policy(policy, policies)
        marker = marker_for_policy(policy, fallback_index)
        if policy not in POLICY_MARKERS:
            fallback_index += 1

        x = [point.scores[latency] for point in policy_points]
        y = [point.scores[quality] for point in policy_points]
        ax.plot(
            x,
            y,
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=2.8 if policy == "SimPOTrans" else 2.2,
            markersize=11.0 if policy == "SimPOTrans" else 7.5,
            alpha=0.92,
            label=display_policy(policy),
            zorder=4 if policy == "SimPOTrans" else 3,
        )
    ax.set_xlabel(latency_label(latency))
    ax.set_ylabel(quality_label(quality) if language_pair == "en-de" else "")
    ax.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax.grid(True, axis="x", linestyle=":", alpha=0.16)
    add_axis_padding(ax)
    ax.set_ylim(*QUALITY_Y_LIMITS[quality])
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#BBBBBB")
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "ca" if latency.endswith("(CA)") else "cu"
    latency_slug = latency.split()[0].lower()
    output = output_dir / f"{language_pair}_{quality.lower()}_{latency_slug}_{suffix}.pdf"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def latency_label(metric: str) -> str:
    if metric == "LongLAAL (CA)":
        return r"StreamLAAL$_{CA}$ (ms)"
    if metric == "LongLAAL (CU)":
        return "StreamLAAL (ms)"
    if metric == "LongYAAL (CA)":
        return r"LongYAAL$_{CA}$ (ms)"
    return "LongYAAL (ms)"


def add_axis_padding(ax) -> None:
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    if math.isfinite(xmin) and math.isfinite(xmax) and xmax > xmin:
        pad = 0.06 * (xmax - xmin)
        ax.set_xlim(xmin - pad, xmax + pad)
    if math.isfinite(ymin) and math.isfinite(ymax) and ymax > ymin:
        pad = 0.08 * (ymax - ymin)
        ax.set_ylim(ymin - pad, ymax + pad)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot en-zh stream OmniSTEval quality-latency comparisons.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help=f"Result root. Default: {DEFAULT_ROOT}")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help=f"Plot output directory. Default: {DEFAULT_OUTPUT_DIR}")
    parser.add_argument("--quality", choices=QUALITY_METRICS + ["both"], default="both", help="Quality metric to plot. Default: both")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qualities = QUALITY_METRICS if args.quality == "both" else [args.quality]
    generated = False
    for quality in qualities:
        points = collect_points(args.root, [quality], LATENCY_METRICS)
        if not points:
            warn(f"No valid score files found for {quality} under {args.root}")
            continue
        for latency in LATENCY_METRICS:
            output = plot_quality(points, quality, latency, args.output_dir)
            print(f"Saved {output}")
            generated = True

    if not generated:
        raise SystemExit(f"No valid score files found under {args.root}")


if __name__ == "__main__":
    main()
