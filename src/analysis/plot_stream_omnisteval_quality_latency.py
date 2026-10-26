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
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
matplotlib.set_loglevel("error")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DEFAULT_ROOT = Path("exp_results/stream_results/en-zh")
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT
SCORES_RELATIVE_PATH = Path("omnisteval_longform/scores.tsv")
QUALITY_METRICS = ["COMET", "BLEU", "MetricX-24"]
LATENCY_METRICS = ["LongYAAL (CU)", "LongYAAL (CA)", "LongLAAL (CU)", "LongLAAL (CA)"]
PLOT_FONT_SIZE_PT = 34  # Stays above 9 pt when scaled to 0.29 of AAAI text width.
PLOT_TICK_FONT_SIZE_PT = 28
LEGEND_FONT_SIZE_PT = 18

QUALITY_Y_LIMITS = {
    "COMET": (0.45, 0.90),
    "BLEU": (0.0, 50.0),
    "MetricX-24": (-10.0, -2.5),
}

TRAIN_STAGE_QUALITY_Y_LIMITS = {
    "COMET": (0.20, 0.95),
    "BLEU": (0.0, 45.0),
    "MetricX-24": (-21.0, -2.0),
}

POLICY_ORDER = [
    "SimulSense",
    "InfiniSST",
    "HPO",
    "SimPOTrans",
    "SFT",
    "RL-Stage I",
    "RL-Stage II",
    "COMET",
    "COMET+Mono.",
    "COMET+Rep.",
    "COMET+Mono.+Rep.",
    "Chunk Size=1s",
    "Chunk Size=2s",
    "Chunk Size=3s",
]

SPECIAL_POLICY_COLORS = {
    "Chunk Size=1s": "#3A7CA5",  # blue
    "Chunk Size=2s": "#C84654",  # deep red
    "Chunk Size=3s": "#2A9D8F",  # teal
    "COMET": "#3A7CA5",  # blue
    "COMET+Mono.": "#2A9D8F",  # teal
    "COMET+Rep.": "#E9A23B",  # golden orange
    "COMET+Mono.+Rep.": "#C84654",  # deep red
    "SFT": "#56B4E9",  # sky blue
    "RL-Stage I": "#E69F00",  # orange
    "RL-Stage II": "#C45147",  # red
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

EMPHASIZED_POLICIES = {"SimPOTrans", "COMET+Mono.+Rep.", "Chunk Size=2s"}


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


def save_aaai_pdf(fig, output: Path, tight: bool = True) -> None:
    """Save an embedded-font, CMYK PDF suitable for AAAI submission."""
    ghostscript = shutil.which("gs")
    if ghostscript is None:
        raise RuntimeError("Ghostscript is required to embed Type 1 fonts and convert plots to CMYK")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aaai-pdf-", dir=output.parent) as temp_dir:
        temp_root = Path(temp_dir)
        source = temp_root / "source.pdf"
        converted = temp_root / "converted.pdf"
        fig.savefig(source, bbox_inches="tight" if tight else None)
        subprocess.run(
            [
                ghostscript,
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.7",
                "-dEmbedAllFonts=true",
                "-dSubsetFonts=true",
                "-dCompressFonts=true",
                "-dOverrideICC=true",
                "-sColorConversionStrategy=CMYK",
                "-sProcessColorModel=DeviceCMYK",
                "-dPDFSETTINGS=/prepress",
                f"-sOutputFile={converted}",
                str(source),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        converted.replace(output)


def plot_standalone_legend(output: Path) -> Path:
    plt.rcParams.update(
        {
            "font.family": "Times",
            "font.size": LEGEND_FONT_SIZE_PT,
            "legend.fontsize": LEGEND_FONT_SIZE_PT,
            "pdf.use14corefonts": True,
            "ps.useafm": True,
        }
    )
    policies = ["SimulSense", "InfiniSST", "HPO", "SimPOTrans"]
    handles = []
    fallback_index = 0
    for policy in policies:
        marker = marker_for_policy(policy, fallback_index)
        if policy not in POLICY_MARKERS:
            fallback_index += 1
        handles.append(
            Line2D(
                [0],
                [0],
                color=color_for_policy(policy, policies),
                marker=marker,
                linestyle="-",
                linewidth=2.8 if policy in EMPHASIZED_POLICIES else 2.2,
                markersize=11.0 if policy == "SimPOTrans" else 7.5,
                alpha=0.92,
                label=display_policy(policy),
            )
        )

    fig = plt.figure(figsize=(14.0, 1.2))
    fig.legend(
        handles=handles,
        loc="center",
        ncol=4,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.35,
    )
    save_aaai_pdf(fig, output)
    plt.close(fig)
    return output


def plot_quality(
    points: list[ResultPoint],
    quality: str,
    latency: str,
    output_dir: Path,
    show_x_label: bool | None = None,
    show_y_label: bool | None = None,
    show_language_title: bool = True,
    quality_label_override: str | None = None,
    show_legend: bool = False,
    output_path: Path | None = None,
) -> Path:
    language_pair = next(
        (part for part in reversed(output_dir.parts) if re.fullmatch(r"[a-z]{2}-[a-z]{2}", part)),
        "en-zh",
    )
    plt.rcParams.update(
        {
            "font.family": "Times",
            "font.size": PLOT_FONT_SIZE_PT,
            "axes.labelsize": PLOT_FONT_SIZE_PT,
            "axes.titlesize": PLOT_FONT_SIZE_PT,
            "axes.linewidth": 1.8,
            "legend.fontsize": PLOT_FONT_SIZE_PT,
            "xtick.labelsize": PLOT_TICK_FONT_SIZE_PT,
            "ytick.labelsize": PLOT_TICK_FONT_SIZE_PT,
            "xtick.major.width": 1.8,
            "ytick.major.width": 1.8,
            "pdf.use14corefonts": True,
            "ps.useafm": True,
            "axes.unicode_minus": False,
            "figure.dpi": 140,
        }
    )
    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    axes_bottom = 0.20 if show_legend else 0.24
    axes_top = 0.92 if show_legend else 0.86
    if quality == "COMET" and show_language_title:
        language_title = {"en-zh": "En-Zh", "en-de": "En-De", "en-ja": "En-Ja"}.get(
            language_pair, language_pair
        )
        ax.set_title(language_title, fontweight="bold", pad=10)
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

        latency_scale = 0.001 if latency.startswith("LongYAAL") else 1.0
        x = [point.scores[latency] * latency_scale for point in policy_points]
        y = [point.scores[quality] for point in policy_points]
        ax.plot(
            x,
            y,
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=2.8 if policy in EMPHASIZED_POLICIES else 2.2,
            markersize=11.0 if policy == "SimPOTrans" else 7.5,
            alpha=0.92,
            label=display_policy(policy),
            zorder=4 if policy in EMPHASIZED_POLICIES else 3,
        )
    ax.set_xlabel(
        latency_label(latency)
        if (show_x_label if show_x_label is not None else quality == "BLEU")
        else ""
    )
    default_y_label = (
        "–MetricX"
        if language_pair == "en-de" and quality == "MetricX-24"
        else quality_label(quality)
    )
    y_label_text = (
        (quality_label_override or default_y_label)
        if (show_y_label if show_y_label is not None else language_pair == "en-de")
        else ""
    )
    ax.set_ylabel("")
    if y_label_text:
        y_label_x = {"BLEU": 0.0519, "COMET": 0.05955, "MetricX-24": 0.06}.get(
            quality, 0.06
        )
        fig.text(
            y_label_x,
            (axes_bottom + axes_top) / 2,
            y_label_text,
            rotation=90,
            ha="center",
            va="center",
            fontsize=PLOT_FONT_SIZE_PT,
        )
    ax.grid(True, axis="y", linestyle="--", linewidth=1.8, alpha=0.32)
    ax.grid(True, axis="x", linestyle=":", linewidth=1.8, alpha=0.16)
    add_axis_padding(ax)
    quality_y_limits = (
        TRAIN_STAGE_QUALITY_Y_LIMITS if "train_stage_compare" in output_dir.parts else QUALITY_Y_LIMITS
    )
    ax.set_ylim(*quality_y_limits[quality])
    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        legend_title = None
        legend_loc = "lower right"
        legend_ncol = 1
        if "chunk-size_ablation" in output_dir.parts:
            label_map = {
                "Chunk Size=1s": "1 s",
                "Chunk Size=2s": "2 s",
                "Chunk Size=3s": "3 s",
            }
            labels = [label_map.get(label, label) for label in labels]
        elif "rewards_ablation" in output_dir.parts:
            label_map = {
                "COMET+Mono.": "+Mono.",
                "COMET+Rep.": "+Rep.",
                "COMET+Mono.+Rep.": "+Mono.+Rep.",
            }
            labels = [label_map.get(label, label) for label in labels]
        elif "train_stage_compare" in output_dir.parts:
            label_map = {"RL-Stage I": "RL-I", "RL-Stage II": "RL-II"}
            labels = [label_map.get(label, label) for label in labels]
            legend_loc = "lower right"
        legend = ax.legend(
            handles,
            labels,
            title=legend_title,
            loc=legend_loc,
            ncol=legend_ncol,
            frameon=True,
            framealpha=0.92,
            edgecolor="#BBBBBB",
            fontsize=PLOT_TICK_FONT_SIZE_PT,
            title_fontsize=PLOT_TICK_FONT_SIZE_PT,
            borderpad=0.22,
            columnspacing=0.55,
            handlelength=0.8,
            handletextpad=0.25,
            labelspacing=0.12,
        )
        legend.get_frame().set_linewidth(1.8)
    fig.subplots_adjust(left=0.25, right=0.96, bottom=axes_bottom, top=axes_top)

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "ca" if latency.endswith("(CA)") else "cu"
    latency_slug = latency.split()[0].lower()
    output = output_path or (
        output_dir / f"{language_pair}_{quality.lower()}_{latency_slug}_{suffix}.pdf"
    )
    save_aaai_pdf(fig, output, tight=False)
    plt.close(fig)
    return output


def latency_label(metric: str) -> str:
    if metric == "LongLAAL (CA)":
        return "StreamLAAL-CA (ms)"
    if metric == "LongLAAL (CU)":
        return "StreamLAAL (ms)"
    if metric == "LongYAAL (CA)":
        return "LongYAAL-CA (s)"
    return "LongYAAL (s)"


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
    parser.add_argument("--latency", choices=LATENCY_METRICS + ["all"], default="all", help="Latency metric to plot. Default: all")
    parser.add_argument("--show-x-label", action="store_true", default=None, help="Force the X-axis label to be shown")
    parser.add_argument("--show-y-label", action="store_true", default=None, help="Force the Y-axis label to be shown")
    parser.add_argument("--hide-language-title", action="store_true", help="Hide the language-pair title above COMET plots")
    parser.add_argument("--y-label", help="Override the Y-axis label text")
    parser.add_argument("--legend-output", type=Path, help="Write a standalone horizontal legend PDF")
    parser.add_argument("--show-legend", action="store_true", help="Draw the legend inside each plot")
    parser.add_argument("--output-file", type=Path, help="Write a single selected plot to this exact path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qualities = QUALITY_METRICS if args.quality == "both" else [args.quality]
    latencies = LATENCY_METRICS if args.latency == "all" else [args.latency]
    if args.output_file and (len(qualities) != 1 or len(latencies) != 1):
        raise SystemExit("--output-file requires one quality metric and one latency metric")
    generated = False
    for quality in qualities:
        points = collect_points(args.root, [quality], latencies)
        if not points:
            warn(f"No valid score files found for {quality} under {args.root}")
            continue
        for latency in latencies:
            output = plot_quality(
                points,
                quality,
                latency,
                args.output_dir,
                show_x_label=args.show_x_label,
                show_y_label=args.show_y_label,
                show_language_title=not args.hide_language_title,
                quality_label_override=args.y_label,
                show_legend=args.show_legend,
                output_path=args.output_file,
            )
            print(f"Saved {output}")
            generated = True

    if args.legend_output:
        legend_output = plot_standalone_legend(args.legend_output)
        print(f"Saved {legend_output}")
        generated = True

    if not generated:
        raise SystemExit(f"No valid score files found under {args.root}")


if __name__ == "__main__":
    main()
