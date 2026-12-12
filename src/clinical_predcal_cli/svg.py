"""Deterministic, dependency-free SVG graphics.

The generators emit plain SVG 1.1 with fixed coordinates.  Floating point
coordinates are rounded to two decimals so that the same input produces the
same bytes on every platform.
"""

from __future__ import annotations

import math
from xml.sax.saxutils import escape

FONT = "font-family=\"-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif\""

PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#7F3C8D",
    "#11A579",
    "#3969AC",
    "#F2B701",
]

INK = "#1f2933"
MUTED = "#52606d"
GRID = "#d9e2ec"
FRAME = "#9fb3c8"


def _n(value: float) -> str:
    if not math.isfinite(value):
        value = 0.0
    return f"{value:.2f}"


class Svg:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.width = width
        self.height = height
        self.title = title
        self.parts: list[str] = []

    def add(self, markup: str) -> None:
        self.parts.append(markup)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = "none",
        stroke: str = "none",
        stroke_width: float = 1.0,
        opacity: float | None = None,
        rx: float = 0.0,
    ) -> None:
        extra = f' opacity="{_n(opacity)}"' if opacity is not None else ""
        self.add(
            f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" '
            f'rx="{_n(rx)}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{_n(stroke_width)}"{extra}/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = INK,
        stroke_width: float = 1.0,
        dash: str | None = None,
        opacity: float | None = None,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if opacity is not None:
            extra += f' opacity="{_n(opacity)}"'
        self.add(
            f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" '
            f'stroke="{stroke}" stroke-width="{_n(stroke_width)}"{extra}/>'
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str = INK,
        stroke: str = "none",
        stroke_width: float = 1.0,
    ) -> None:
        self.add(
            f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(r)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{_n(stroke_width)}"/>'
        )

    def path(
        self,
        d: str,
        *,
        fill: str = "none",
        stroke: str = INK,
        stroke_width: float = 2.0,
        dash: str | None = None,
        opacity: float | None = None,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if opacity is not None:
            extra += f' opacity="{_n(opacity)}"'
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{_n(stroke_width)}" stroke-linejoin="round" '
            f'stroke-linecap="round"{extra}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size: float = 12.0,
        fill: str = INK,
        anchor: str = "start",
        weight: str = "normal",
        rotate: float | None = None,
    ) -> None:
        transform = f' transform="rotate({_n(rotate)} {_n(x)} {_n(y)})"' if rotate else ""
        self.add(
            f'<text x="{_n(x)}" y="{_n(y)}" font-size="{_n(size)}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" {FONT}{transform}>'
            f"{escape(content)}</text>"
        )

    def render(self) -> str:
        body = "\n".join(self.parts)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
            f'role="img" aria-label="{escape(self.title)}">\n'
            f"<title>{escape(self.title)}</title>\n"
            f'<rect width="100%" height="100%" fill="#ffffff"/>\n'
            f"{body}\n</svg>\n"
        )


def _axis_frame(
    svg: Svg,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> None:
    svg.rect(x0, y0, x1 - x0, y1 - y0, fill="#ffffff", stroke=FRAME, stroke_width=1.0)


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "NA"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    return f"{value:.{digits}f}"


def calibration_svg(
    result: dict,
    *,
    title: str = "Calibration plot",
    width: int = 760,
    height: int = 580,
    probabilities: list[float] | None = None,
) -> str:
    """Calibration plot with ideal line, binned estimates, smooth curve and rug."""
    svg = Svg(width, height, title)
    left, right, top, bottom = 74.0, 30.0, 58.0, 120.0
    x0, x1 = left, width - right
    y0, y1 = top, height - bottom
    hist_top = y1 + 26.0
    hist_bottom = y1 + 66.0

    svg.text(width / 2.0, 30.0, title, size=17, anchor="middle", weight="600")

    for i in range(6):
        frac = i / 5.0
        x = x0 + frac * (x1 - x0)
        y = y1 - frac * (y1 - y0)
        svg.line(x, y0, x, y1, stroke=GRID, stroke_width=0.8)
        svg.line(x0, y, x1, y, stroke=GRID, stroke_width=0.8)
        svg.text(x, y1 + 17.0, f"{frac:.1f}", size=11, fill=MUTED, anchor="middle")
        svg.text(x0 - 10.0, y + 4.0, f"{frac:.1f}", size=11, fill=MUTED, anchor="end")

    _axis_frame(svg, x0, y0, x1, y1)
    svg.line(x0, y1, x1, y0, stroke="#7b8794", stroke_width=1.2, dash="6 5")

    weak = result.get("weak_calibration", {})
    a = weak.get("intercept")
    b = weak.get("slope")
    if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
        segments: list[str] = []
        for i in range(241):
            p = 0.001 + (0.998) * i / 240.0
            eta = a + b * math.log(p / (1.0 - p))
            cal = 1.0 / (1.0 + math.exp(-eta)) if eta >= 0 else math.exp(eta) / (1.0 + math.exp(eta))
            if cal < 0.0 or cal > 1.0:
                continue
            x = x0 + p * (x1 - x0)
            y = y1 - cal * (y1 - y0)
            segments.append(("M" if not segments else "L") + f" {_n(x)} {_n(y)}")
        if segments:
            svg.path(" ".join(segments), stroke="#b23a48", stroke_width=2.2)

    for entry in result.get("bins", []):
        px = float(entry["mean_predicted"])
        py = float(entry["observed_rate"])
        low = float(entry["wilson_low"])
        high = float(entry["wilson_high"])
        x = x0 + px * (x1 - x0)
        y = y1 - py * (y1 - y0)
        yl = y1 - low * (y1 - y0)
        yh = y1 - high * (y1 - y0)
        svg.line(x, yh, x, yl, stroke="#0072B2", stroke_width=1.3, opacity=0.75)
        svg.line(x - 4.0, yh, x + 4.0, yh, stroke="#0072B2", stroke_width=1.3, opacity=0.75)
        svg.line(x - 4.0, yl, x + 4.0, yl, stroke="#0072B2", stroke_width=1.3, opacity=0.75)
        svg.circle(x, y, 4.2, fill="#0072B2", stroke="#ffffff", stroke_width=1.2)

    # Rug / histogram of predicted probabilities.
    counts = [0] * 25
    if probabilities:
        for value in probabilities:
            index = min(24, max(0, int(value * 25)))
            counts[index] += 1
    else:
        total = sum(int(entry["n"]) for entry in result.get("bins", []))
        for value_index in range(25):
            centre = (value_index + 0.5) / 25.0
            counts[value_index] = 1 if total else 0
        counts[0] = total if total else 0
    peak = max(counts) if counts else 0.0
    bar_w = (x1 - x0) / 25.0
    for i, count in enumerate(counts):
        if count <= 0:
            continue
        bar_h = (hist_bottom - hist_top) * (count / peak) if peak > 0 else 0.0
        svg.rect(
            x0 + i * bar_w + 0.6,
            hist_bottom - bar_h,
            bar_w - 1.2,
            bar_h,
            fill="#bcccdc",
            stroke="#bcccdc",
            stroke_width=0.5,
        )
    svg.line(x0, hist_bottom, x1, hist_bottom, stroke=FRAME, stroke_width=0.8)
    svg.text(x0, hist_bottom + 16.0, "Distribution of predicted probabilities", size=10.5, fill=MUTED)
    svg.text((x0 + x1) / 2.0, height - 26.0, "Predicted probability", size=12.5, anchor="middle")
    svg.text(24.0, (y0 + y1) / 2.0, "Observed proportion", size=12.5, anchor="middle", rotate=-90)

    auc = result.get("auc", {})
    brier = result.get("brier", {})
    oe = result.get("oe_ratio", {})
    citl = result.get("citl", {})
    lines = [
        f"AUC {_fmt(auc.get('auc'))} (95% CI {_fmt(auc.get('ci_low'))}-{_fmt(auc.get('ci_high'))})",
        f"Calibration slope {_fmt(weak.get('slope'))}",
        f"CITL (intercept) {_fmt(citl.get('intercept'))}",
        f"Brier {_fmt(brier.get('brier'))} (scaled {_fmt(brier.get('scaled_brier'))})",
        f"O/E {_fmt(oe.get('ratio'))} ({_fmt(oe.get('ci_low'))}-{_fmt(oe.get('ci_high'))})",
        f"ICI {_fmt(result.get('calibration_error', {}).get('ici'))}",
    ]
    box_w = 268.0
    box_h = 18.0 * len(lines) + 14.0
    svg.rect(x0 + 12.0, y0 + 12.0, box_w, box_h, fill="#ffffff", stroke="#d9e2ec", rx=3.0, opacity=0.94)
    for i, line in enumerate(lines):
        svg.text(x0 + 22.0, y0 + 30.0 + i * 18.0, line, size=11.0, fill=INK)

    # Legend for line styles, placed in the empty lower-right corner.
    lx = x1 - 196.0
    ly = y1 - 74.0
    svg.rect(lx - 10.0, ly - 14.0, 194.0, 76.0, fill="#ffffff", stroke="#e4ebf2", rx=3.0, opacity=0.95)
    svg.line(lx, ly, lx + 24.0, ly, stroke="#7b8794", stroke_width=1.2, dash="6 5")
    svg.text(lx + 30.0, ly + 4.0, "Ideal", size=10.5, fill=MUTED)
    svg.line(lx, ly + 20.0, lx + 24.0, ly + 20.0, stroke="#b23a48", stroke_width=2.2)
    svg.text(lx + 30.0, ly + 24.0, "Logistic calibration", size=10.5, fill=MUTED)
    svg.circle(lx + 12.0, ly + 40.0, 3.8, fill="#0072B2", stroke="#ffffff", stroke_width=1.0)
    svg.text(lx + 30.0, ly + 44.0, "Grouped estimate (95% CI)", size=10.5, fill=MUTED)

    return svg.render()


def _nice_ticks(low: float, high: float, target: int = 5) -> list[float]:
    span = high - low
    if span <= 0:
        return [low]
    magnitude = 10.0 ** math.floor(math.log10(span / target))
    step = magnitude * 10.0
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        candidate = multiplier * magnitude
        if span / candidate <= target + 0.5:
            step = candidate
            break
    start = math.ceil(low / step - 1e-9) * step
    ticks: list[float] = []
    value = start
    while value <= high + 1e-9 and len(ticks) < 20:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _clipped_path(
    points: list[tuple[float, float]],
    xmap,
    ymap,
    y_min: float,
) -> str:
    segments: list[list[str]] = []
    current: list[str] = []
    for x, y in points:
        if not math.isfinite(y) or y < y_min - 1e-12:
            if current:
                segments.append(current)
                current = []
            continue
        token = ("M" if not current else "L") + f" {_n(xmap(x))} {_n(ymap(max(y, y_min)))}"
        current.append(token)
    if current:
        segments.append(current)
    return " ".join(" ".join(segment) for segment in segments)


def dca_svg(
    result: dict,
    *,
    title: str | None = None,
    width: int = 760,
    height: int = 540,
    y_min_override: float | None = None,
) -> str:
    """Decision curve plot with treat-all, treat-none and model curves."""
    thresholds = [float(v) for v in result.get("thresholds", [])]
    if not thresholds:
        thresholds = [0.01, 0.99]
    series: dict[str, list[tuple[float, float]]] = {}
    series["Treat all"] = [
        (float(row["threshold"]), float(row["net_benefit"]))
        for row in result.get("treat_all", [])
    ]
    series["Treat none"] = [(t, 0.0) for t in thresholds]
    for index, (name, rows) in enumerate(result.get("models", {}).items()):
        series[name] = [
            (float(row["threshold"]), float(row["net_benefit"])) for row in rows
        ]

    all_values = [y for points in series.values() for _, y in points if math.isfinite(y)]
    raw_min = min(all_values) if all_values else -0.05
    raw_max = max(all_values) if all_values else 0.2
    y_min = y_min_override if y_min_override is not None else max(-0.10, raw_min)
    y_max = max(0.02, raw_max * 1.08 + 0.005)
    if y_max <= y_min:
        y_max = y_min + 0.05

    plot_title = title or (
        f"Decision curve analysis (n={result.get('n', '?')}, "
        f"prevalence={_fmt(result.get('prevalence'))})"
    )
    svg = Svg(width, height, plot_title)
    left, right, top, bottom = 76.0, 210.0, 58.0, 72.0
    x0, x1 = left, width - right
    y0, y1 = top, height - bottom

    def xmap(t: float) -> float:
        return x0 + t * (x1 - x0)

    def ymap(v: float) -> float:
        return y1 - (v - y_min) / (y_max - y_min) * (y1 - y0)

    svg.text((x0 + x1) / 2.0, 30.0, plot_title, size=16.5, anchor="middle", weight="600")

    ticks = _nice_ticks(y_min, y_max)
    for value in ticks:
        y = ymap(value)
        svg.line(x0, y, x1, y, stroke=GRID, stroke_width=0.8)
        svg.text(x0 - 10.0, y + 4.0, f"{value:.2f}", size=11, fill=MUTED, anchor="end")
    if not ticks or abs(ticks[0] - y_min) > 1e-9:
        svg.text(x0 - 10.0, ymap(y_min) + 4.0, f"{y_min:.2f}", size=11, fill=MUTED, anchor="end")
    for i in range(6):
        frac = i / 5.0
        x = x0 + frac * (x1 - x0)
        svg.line(x, y0, x, y1, stroke=GRID, stroke_width=0.6, opacity=0.7)
        svg.text(x, y1 + 18.0, f"{frac:.1f}", size=11, fill=MUTED, anchor="middle")

    _axis_frame(svg, x0, y0, x1, y1)
    svg.line(x0, ymap(0.0), x1, ymap(0.0), stroke="#9fb3c8", stroke_width=1.0)

    model_names = list(result.get("models", {}))
    for name in model_names:
        points = series.get(name, [])
        if not points:
            continue
        color = PALETTE[model_names.index(name) % len(PALETTE)]
        svg.path(_clipped_path(points, xmap, ymap, y_min), stroke=color, stroke_width=2.3)

    svg.path(
        _clipped_path(series["Treat all"], xmap, ymap, y_min),
        stroke="#52606d",
        stroke_width=2.0,
        dash="7 4",
    )
    svg.path(
        _clipped_path(series["Treat none"], xmap, ymap, y_min),
        stroke="#1f2933",
        stroke_width=1.6,
        dash="2 4",
    )

    svg.text((x0 + x1) / 2.0, height - 24.0, "Threshold probability", size=12.5, anchor="middle")
    svg.text(26.0, (y0 + y1) / 2.0, "Net benefit", size=12.5, anchor="middle", rotate=-90)

    entries = [(f"Model {i + 1}: {name}", PALETTE[i % len(PALETTE)], None) for i, name in enumerate(model_names)]
    entries.append(("Treat all", "#52606d", "7 4"))
    entries.append(("Treat none", "#1f2933", "2 4"))
    legend_x = x1 + 22.0
    legend_y = y0 + 16.0
    for i, (label, color, dash) in enumerate(entries):
        y = legend_y + i * 21.0
        svg.line(legend_x, y, legend_x + 22.0, y, stroke=color, stroke_width=2.2, dash=dash)
        svg.text(legend_x + 29.0, y + 4.0, label, size=10.5, fill=INK)

    summary = result.get("summary", {})
    if summary:
        svg.text(legend_x, legend_y + len(entries) * 21.0 + 14.0, "Thresholds beating", size=10.0, fill=MUTED)
        svg.text(legend_x, legend_y + len(entries) * 21.0 + 28.0, "treat all and none:", size=10.0, fill=MUTED)
        offset = 44.0
        for i, name in enumerate(model_names):
            span = summary.get(name, {})
            low, high = span.get("low"), span.get("high")
            label = "none" if low is None else f"{low:.2f}-{high:.2f}"
            svg.text(
                legend_x,
                legend_y + len(entries) * 21.0 + offset + i * 15.0,
                f"M{i + 1}: {label}",
                size=9.5,
                fill=MUTED,
            )

    return svg.render()
