#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


PASTEL_BLUE = (0.36, 0.60, 0.78)
PASTEL_GREEN = (0.42, 0.72, 0.60)
PASTEL_PINK = (0.88, 0.46, 0.50)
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
        return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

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
        # Four cubic Beziers approximate a circle.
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
    parser = argparse.ArgumentParser(description="Plot CosyVoice3 RTF benchmark metrics as one PDF figure.")
    parser.add_argument("--input", type=Path, default=Path("tests/cosyvoice3_samples/rtf_results.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("tests/cosyvoice3_samples/rtf_metrics_by_chars.pdf"))
    parser.add_argument("--min-chars", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=32)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append({
                "text_chars": int(row["text_chars"]),
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "audio_seconds": float(row["audio_seconds"]),
                "rtf": float(row["rtf"]),
            })
    if not rows:
        raise ValueError(f"No benchmark rows found in {path}")
    return rows


def filter_rows(rows: list[dict], min_chars: int, max_chars: int) -> list[dict]:
    filtered = [row for row in rows if min_chars <= row["text_chars"] <= max_chars]
    if not filtered:
        raise ValueError(f"No benchmark rows found for {min_chars} <= text_chars <= {max_chars}")
    return filtered


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["text_chars"], []).append(row)
    summary = []
    for chars in sorted(grouped):
        group = grouped[chars]
        item = {"text_chars": chars, "runs": len(group)}
        for metric in ("elapsed_seconds", "audio_seconds", "rtf"):
            values = [row[metric] for row in group]
            item[f"{metric}_mean"] = statistics.mean(values)
            item[f"{metric}_stdev"] = statistics.stdev(values) if len(values) > 1 else 0.0
        item["rtf_weighted"] = sum(row["elapsed_seconds"] for row in group) / sum(row["audio_seconds"] for row in group)
        summary.append(item)
    return summary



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


def draw_plot(summary: list[dict], path: Path) -> None:
    width, height = 900, 560
    left, right, bottom, top = 96, 100, 82, 34
    plot_w = width - left - right
    plot_h = height - top - bottom
    canvas = PdfCanvas(width, height)

    chars = [item["text_chars"] for item in summary]
    x_min, x_max = min(chars), max(chars)
    seconds_max = max(max(item["elapsed_seconds_mean"], item["audio_seconds_mean"]) for item in summary) * 1.12
    rtf_max = max(max(item["rtf_mean"] for item in summary) * 1.15, 1.1)
    second_ticks = nice_ticks(seconds_max)
    rtf_ticks = nice_ticks(rtf_max)
    seconds_top = second_ticks[-1]
    rtf_top = rtf_ticks[-1]

    def sx(x: float) -> float:
        if x_min == x_max:
            return left + plot_w / 2
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy_seconds(y: float) -> float:
        return bottom + (y / seconds_top) * plot_h

    def sy_rtf(y: float) -> float:
        return bottom + (y / rtf_top) * plot_h

    for tick in second_ticks:
        y = sy_seconds(tick)
        canvas.line(left, y, width - right, y, GRID, 0.8)
        canvas.text(left - 14, y - 5, f"{tick:g}", 11, MID, "right")
    for tick in rtf_ticks:
        y = sy_rtf(tick)
        canvas.text(width - right + 14, y - 5, f"{tick:g}", 11, MID, "left")

    canvas.line(left, bottom, width - right, bottom, DARK, 1.2)
    canvas.line(left, bottom + plot_h, width - right, bottom + plot_h, DARK, 1.2)
    canvas.line(left, bottom, left, bottom + plot_h, DARK, 1.2)
    canvas.line(width - right, bottom, width - right, bottom + plot_h, DARK, 1.2)

    if rtf_top >= 1.0:
        y = sy_rtf(1.0)
        # Dashed line approximation.
        x = left
        while x < width - right:
            canvas.line(x, y, min(x + 9, width - right), y, MID, 0.8)
            x += 16
        canvas.text(width - right - 6, y + 8, "RTF = 1", 10, MID, "right")

    for x_value in chars:
        x = sx(x_value)
        canvas.line(x, bottom, x, bottom - 6, DARK, 1.0)
        canvas.text(x, bottom - 27, str(x_value), 11, MID, "center")

    canvas.text(width / 2, 34, "Input Length", 20, DARK, "center")
    canvas.vertical_text(42, bottom + plot_h / 2, "Time (s)", 20, DARK)
    canvas.vertical_text(width - 44, bottom + plot_h / 2, "RTF", 20, DARK)

    series = [
        ("Generation Time", "elapsed_seconds_mean", "elapsed_seconds_stdev", PASTEL_BLUE, sy_seconds),
        ("Generated Audio Duration", "audio_seconds_mean", "audio_seconds_stdev", PASTEL_GREEN, sy_seconds),
        ("RTF", "rtf_mean", "rtf_stdev", PASTEL_PINK, sy_rtf),
    ]
    for label, mean_key, sd_key, color, sy in series:
        points = [(sx(item["text_chars"]), sy(item[mean_key])) for item in summary]
        canvas.polyline(points, color, 3.0)
        for item, (x, y) in zip(summary, points):
            sd = item[sd_key]
            y_hi = sy(item[mean_key] + sd)
            y_lo = sy(max(0.0, item[mean_key] - sd))
            canvas.line(x, y_lo, x, y_hi, color, 1.2)
            canvas.line(x - 5, y_lo, x + 5, y_lo, color, 1.2)
            canvas.line(x - 5, y_hi, x + 5, y_hi, color, 1.2)
            canvas.circle(x, y, 4.4, color)

    all_points = []
    for _label, mean_key, _sd_key, _color, sy in series:
        all_points.extend((sx(item["text_chars"]), sy(item[mean_key])) for item in summary)
    legend_w, legend_h = 320, 78
    candidates = [
        (left + 14, bottom + plot_h - legend_h - 14),
        (width - right - legend_w - 14, bottom + plot_h - legend_h - 14),
        (left + 14, bottom + 14),
        (width - right - legend_w - 14, bottom + 14),
    ]
    def overlap_score(pos: tuple[float, float]) -> int:
        x0, y0 = pos
        return sum(x0 - 10 <= x <= x0 + legend_w + 10 and y0 - 10 <= y <= y0 + legend_h + 10 for x, y in all_points)
    legend_x, legend_bottom = min(candidates, key=overlap_score)
    legend_y = legend_bottom + legend_h - 22
    for index, (label, _mean, _sd, color, _sy) in enumerate(series):
        y = legend_y - index * 24
        canvas.line(legend_x, y + 4, legend_x + 28, y + 4, color, 3.4)
        canvas.circle(legend_x + 14, y + 4, 4.0, color)
        canvas.text(legend_x + 44, y - 1, label, 15, DARK, "left")

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    args = parse_args()
    rows = filter_rows(load_rows(args.input), args.min_chars, args.max_chars)
    summary = summarize(rows)
    draw_plot(summary, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
