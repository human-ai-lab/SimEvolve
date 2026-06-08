#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


COLORS = {
    "spontaneous": (0.36, 0.60, 0.78),
    "duration_120ms": (0.42, 0.72, 0.60),
    "duration_170ms": (0.88, 0.58, 0.36),
    "duration_300ms": (0.78, 0.45, 0.66),
}
LABELS = {
    "spontaneous": "Spontaneous",
    "duration_120ms": "Duration 120 ms",
    "duration_170ms": "Duration 170 ms",
    "duration_300ms": "Duration 300 ms",
}
LANGUAGE_LABELS = {"zh": "Chinese", "en": "English"}
DARK = (0.18, 0.18, 0.18)
MID = (0.48, 0.48, 0.48)
GRID = (0.84, 0.84, 0.84)


class PdfCanvas:
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.commands: list[str] = []

    @staticmethod
    def _escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    @staticmethod
    def _rgb(color: tuple[float, float, float]) -> str:
        return f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f}"

    def stroke_color(self, color: tuple[float, float, float]) -> None:
        self.commands.append(f"{self._rgb(color)} RG")

    def fill_color(self, color: tuple[float, float, float]) -> None:
        self.commands.append(f"{self._rgb(color)} rg")

    def line_width(self, width: float) -> None:
        self.commands.append(f"{width:.2f} w")

    def line(self, x1: float, y1: float, x2: float, y2: float, color=DARK, width: float = 1.0) -> None:
        self.stroke_color(color)
        self.line_width(width)
        self.commands.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, points: list[tuple[float, float]], color=DARK, width: float = 2.0) -> None:
        if not points:
            return
        self.stroke_color(color)
        self.line_width(width)
        head, *tail = points
        command = [f"{head[0]:.2f} {head[1]:.2f} m"]
        command.extend(f"{x:.2f} {y:.2f} l" for x, y in tail)
        command.append("S")
        self.commands.append(" ".join(command))

    def circle(self, x: float, y: float, r: float, color=DARK) -> None:
        k = 0.5522847498 * r
        self.fill_color(color)
        self.commands.append(
            " ".join([
                f"{x + r:.2f} {y:.2f} m",
                f"{x + r:.2f} {y + k:.2f} {x + k:.2f} {y + r:.2f} {x:.2f} {y + r:.2f} c",
                f"{x - k:.2f} {y + r:.2f} {x - r:.2f} {y + k:.2f} {x - r:.2f} {y:.2f} c",
                f"{x - r:.2f} {y - k:.2f} {x - k:.2f} {y - r:.2f} {x:.2f} {y - r:.2f} c",
                f"{x + k:.2f} {y - r:.2f} {x + r:.2f} {y - k:.2f} {x + r:.2f} {y:.2f} c",
                "f",
            ])
        )

    def text(self, x: float, y: float, text: str, size: float = 10, color=DARK, align: str = "left") -> None:
        escaped = self._escape(text)
        approx_width = len(text) * size * 0.52
        if align == "center":
            x -= approx_width / 2
        elif align == "right":
            x -= approx_width
        self.fill_color(color)
        self.commands.append(f"BT /F1 {size:.1f} Tf {x:.2f} {y:.2f} Td ({escaped}) Tj ET")

    def vertical_text(self, x: float, y: float, text: str, size: float = 10, color=DARK) -> None:
        escaped = self._escape(text)
        approx_width = len(text) * size * 0.52
        self.fill_color(color)
        self.commands.append(f"BT /F1 {size:.1f} Tf 0 1 -1 0 {x:.2f} {y - approx_width / 2:.2f} Tm ({escaped}) Tj ET")

    def save(self, path: Path) -> None:
        stream = "\n".join(self.commands).encode("utf-8")
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.0f} {self.height:.0f}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        ]
        chunks = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
        offsets = [0]
        for i, obj in enumerate(objects, start=1):
            offsets.append(sum(len(chunk) for chunk in chunks))
            chunks.append(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
        xref_offset = sum(len(chunk) for chunk in chunks)
        chunks.append(f"xref\n0 {len(objects) + 1}\n".encode())
        chunks.append(b"0000000000 65535 f \n")
        for offset in offsets[1:]:
            chunks.append(f"{offset:010d} 00000 n \n".encode())
        chunks.append(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
        )
        path.write_bytes(b"".join(chunks))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MAGIC-TTS bilingual RTF benchmark results.")
    parser.add_argument("--input", type=Path, default=Path("tests/magictts_samples/rtf_results.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("tests/magictts_samples/rtf_by_language_condition.pdf"))
    parser.add_argument(
        "--metric",
        choices=("generation_rtf", "rtf"),
        default="generation_rtf",
        help="RTF field to plot. generation_rtf falls back to rtf for older result files.",
    )
    parser.add_argument(
        "--outlier-filter",
        choices=("iqr", "none"),
        default="iqr",
        help="Filter outliers within each language/condition/input_length group before averaging.",
    )
    return parser.parse_args()


def load_rows(path: Path, metric: str) -> tuple[list[dict], int]:
    rows = []
    fallback_count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            value = row.get(metric)
            if value is None and metric == "generation_rtf":
                value = row["rtf"]
                fallback_count += 1
            rows.append(
                {
                    "language": str(row["language"]),
                    "condition": str(row["condition"]),
                    "input_length": int(row["input_length"]),
                    "rtf": float(value),
                }
            )
    if not rows:
        raise ValueError(f"No benchmark rows found in {path}")
    return rows, fallback_count


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def filter_iqr(values: list[float]) -> tuple[list[float], int]:
    if len(values) < 4:
        return values, 0
    sorted_values = sorted(values)
    q1 = percentile(sorted_values, 0.25)
    q3 = percentile(sorted_values, 0.75)
    iqr = q3 - q1
    if iqr == 0:
        return values, 0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    filtered = [value for value in values if lower <= value <= upper]
    return filtered or values, len(values) - len(filtered)


def summarize(rows: list[dict], outlier_filter: str) -> tuple[dict[str, dict[str, list[dict]]], int]:
    grouped: dict[tuple[str, str, int], list[float]] = {}
    for row in rows:
        key = (row["language"], row["condition"], row["input_length"])
        grouped.setdefault(key, []).append(row["rtf"])

    dropped_total = 0
    summary: dict[str, dict[str, list[dict]]] = {}
    for (language, condition, input_length), values in grouped.items():
        used_values = values
        dropped = 0
        if outlier_filter == "iqr":
            used_values, dropped = filter_iqr(values)
        dropped_total += dropped
        summary.setdefault(language, {}).setdefault(condition, []).append(
            {
                "input_length": input_length,
                "rtf_mean": statistics.mean(used_values),
                "rtf_stdev": statistics.stdev(used_values) if len(used_values) > 1 else 0.0,
                "runs": len(used_values),
                "raw_runs": len(values),
                "dropped_runs": dropped,
            }
        )
    for by_condition in summary.values():
        for points in by_condition.values():
            points.sort(key=lambda item: item["input_length"])
    return summary, dropped_total


def nice_ticks(max_value: float, count: int = 5) -> list[float]:
    if max_value <= 0:
        return [0.0]
    raw_step = max_value / (count - 1)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    residual = raw_step / magnitude
    if residual <= 1:
        step = magnitude
    elif residual <= 2:
        step = 2 * magnitude
    elif residual <= 5:
        step = 5 * magnitude
    else:
        step = 10 * magnitude
    top = math.ceil(max_value / step) * step
    return [i * step for i in range(int(round(top / step)) + 1)]


def collect_panel_points(summary: dict[str, dict[str, list[dict]]], language: str) -> list[dict]:
    points = []
    for condition_points in summary.get(language, {}).values():
        points.extend(condition_points)
    return points


def choose_legend_position(
    *,
    left: float,
    bottom: float,
    plot_w: float,
    plot_h: float,
    legend_w: float,
    legend_h: float,
    points: list[tuple[float, float]],
) -> tuple[float, float]:
    candidates = [
        (left + 14, bottom + plot_h - legend_h - 12),
        (left + plot_w - legend_w - 14, bottom + plot_h - legend_h - 12),
        (left + 14, bottom + 12),
        (left + plot_w - legend_w - 14, bottom + 12),
    ]

    def score(pos: tuple[float, float]) -> int:
        x0, y0 = pos
        return sum(x0 - 10 <= x <= x0 + legend_w + 10 and y0 - 10 <= y <= y0 + legend_h + 10 for x, y in points)

    return min(candidates, key=score)


def draw_panel(
    *,
    canvas: PdfCanvas,
    summary: dict[str, dict[str, list[dict]]],
    language: str,
    left: float,
    bottom: float,
    plot_w: float,
    plot_h: float,
) -> None:
    panel_points = collect_panel_points(summary, language)
    if not panel_points:
        return
    lengths = sorted({point["input_length"] for point in panel_points})
    x_min, x_max = min(lengths), max(lengths)
    y_max = max(point["rtf_mean"] + point["rtf_stdev"] for point in panel_points) * 1.15
    y_ticks = nice_ticks(max(y_max, 1.1))
    y_top = y_ticks[-1]

    def sx(x: float) -> float:
        if x_min == x_max:
            return left + plot_w / 2
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return bottom + (y / y_top) * plot_h

    canvas.text(left + plot_w / 2, bottom + plot_h + 16, LANGUAGE_LABELS.get(language, language), 18, DARK, "center")
    for tick in y_ticks:
        y = sy(tick)
        canvas.line(left, y, left + plot_w, y, GRID, 0.8)
        canvas.text(left - 12, y - 5, f"{tick:g}", 11, MID, "right")
    canvas.line(left, bottom, left + plot_w, bottom, DARK, 1.2)
    canvas.line(left, bottom + plot_h, left + plot_w, bottom + plot_h, DARK, 1.2)
    canvas.line(left, bottom, left, bottom + plot_h, DARK, 1.2)
    canvas.line(left + plot_w, bottom, left + plot_w, bottom + plot_h, DARK, 1.2)

    if y_top >= 1.0:
        y = sy(1.0)
        x = left
        while x < left + plot_w:
            canvas.line(x, y, min(x + 9, left + plot_w), y, MID, 0.8)
            x += 16
        canvas.text(left + plot_w - 6, y + 8, "RTF = 1", 10, MID, "right")

    for length in lengths:
        x = sx(length)
        canvas.line(x, bottom, x, bottom - 6, DARK, 1.0)
        canvas.text(x, bottom - 25, str(length), 11, MID, "center")

    all_drawn_points = []
    for condition in ("spontaneous", "duration_120ms", "duration_170ms", "duration_300ms"):
        points = summary.get(language, {}).get(condition, [])
        if not points:
            continue
        color = COLORS.get(condition, DARK)
        xy = [(sx(point["input_length"]), sy(point["rtf_mean"])) for point in points]
        all_drawn_points.extend(xy)
        canvas.polyline(xy, color, 3.0)
        for point, (x, y) in zip(points, xy):
            sd = point["rtf_stdev"]
            y_low = sy(max(0.0, point["rtf_mean"] - sd))
            y_high = sy(point["rtf_mean"] + sd)
            canvas.line(x, y_low, x, y_high, color, 1.2)
            canvas.line(x - 5, y_low, x + 5, y_low, color, 1.2)
            canvas.line(x - 5, y_high, x + 5, y_high, color, 1.2)
            canvas.circle(x, y, 4.2, color)

    legend_w, legend_h = 230, 96
    legend_x, legend_bottom = choose_legend_position(
        left=left,
        bottom=bottom,
        plot_w=plot_w,
        plot_h=plot_h,
        legend_w=legend_w,
        legend_h=legend_h,
        points=all_drawn_points,
    )
    legend_y = legend_bottom + legend_h - 20
    legend_items = [
        condition
        for condition in ("spontaneous", "duration_120ms", "duration_170ms", "duration_300ms")
        if condition in summary.get(language, {})
    ]
    for index, condition in enumerate(legend_items):
        y = legend_y - index * 22
        color = COLORS.get(condition, DARK)
        canvas.line(legend_x, y + 4, legend_x + 28, y + 4, color, 3.4)
        canvas.circle(legend_x + 14, y + 4, 4.0, color)
        canvas.text(legend_x + 42, y - 1, LABELS.get(condition, condition), 13, DARK, "left")


def draw_plot(summary: dict[str, dict[str, list[dict]]], path: Path) -> None:
    width, height = 900, 720
    left, right = 96, 38
    bottom_margin, top_margin, panel_gap = 78, 34, 58
    plot_w = width - left - right
    plot_h = (height - bottom_margin - top_margin - panel_gap) / 2
    canvas = PdfCanvas(width, height)

    en_bottom = bottom_margin
    zh_bottom = bottom_margin + plot_h + panel_gap
    draw_panel(canvas=canvas, summary=summary, language="zh", left=left, bottom=zh_bottom, plot_w=plot_w, plot_h=plot_h)
    draw_panel(canvas=canvas, summary=summary, language="en", left=left, bottom=en_bottom, plot_w=plot_w, plot_h=plot_h)

    canvas.vertical_text(32, bottom_margin + (2 * plot_h + panel_gap) / 2, "RTF", 20, DARK)
    canvas.text(width / 2, 28, "Input Length", 20, DARK, "center")

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    args = parse_args()
    rows, fallback_count = load_rows(args.input, args.metric)
    summary, dropped_total = summarize(rows, args.outlier_filter)
    draw_plot(summary, args.output)
    if fallback_count:
        print(f"Used rtf fallback for {fallback_count} row(s) without {args.metric}")
    if args.outlier_filter == "iqr":
        print(f"Dropped {dropped_total} outlier run(s) with IQR filtering")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
