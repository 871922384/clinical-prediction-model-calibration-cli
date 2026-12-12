"""Decision curve analysis (Vickers & Elkin, 2006)."""

from __future__ import annotations

from .io import DataError

DEFAULT_MIN_PT = 0.01
DEFAULT_MAX_PT = 0.99
DEFAULT_STEP = 0.01


def threshold_grid(min_pt: float, max_pt: float, step: float) -> list[float]:
    """Evenly spaced thresholds, rounded to 10 decimals to avoid float drift."""
    if not 0.0 < min_pt < 1.0:
        raise DataError("--min-pt must be in (0, 1)")
    if not 0.0 < max_pt < 1.0:
        raise DataError("--max-pt must be in (0, 1)")
    if max_pt <= min_pt:
        raise DataError("--max-pt must be greater than --min-pt")
    if step <= 0.0:
        raise DataError("--step must be positive")
    if step > max_pt - min_pt:
        raise DataError("--step exceeds the requested threshold range")
    count = int(round((max_pt - min_pt) / step))
    values = [round(min_pt + i * step, 10) for i in range(count + 1)]
    if values[-1] < max_pt - 1e-9:
        values.append(round(max_pt, 10))
    return [v for v in values if 0.0 < v < 1.0]


def parse_thresholds(text: str) -> list[float]:
    values: list[float] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = float(chunk)
        except ValueError:
            raise DataError(f"invalid threshold {chunk!r}") from None
        if not 0.0 < value < 1.0:
            raise DataError(f"threshold {value!r} is outside (0, 1)")
        values.append(value)
    if not values:
        raise DataError("--thresholds did not contain any values")
    return unique(sorted(values))


def unique(values: list[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        if not out or value != out[-1]:
            out.append(value)
    return out


def _validate(y: list[float], models: dict[str, list[float]], n: int) -> None:
    if len(y) != n:
        raise DataError("outcome and model columns have different lengths")
    if n < 5:
        raise DataError("at least 5 records are required for decision curve analysis")
    for index, value in enumerate(y, start=1):
        if value not in (0.0, 1.0):
            raise DataError(f"y: value {value!r} at record {index} is not 0/1")
    events = int(sum(y))
    if events == 0 or events == n:
        raise DataError("decision curve analysis requires both events and non-events")
    for name, values in models.items():
        if len(values) != n:
            raise DataError(f"{name}: length differs from the outcome column")
        for index, value in enumerate(values, start=1):
            if not 0.0 <= value <= 1.0:
                raise DataError(
                    f"{name}: value {value!r} at record {index} is outside [0, 1]"
                )


def _net_benefit(tp: int, fp: int, n: int, pt: float) -> float:
    odds = pt / (1.0 - pt)
    return tp / n - (fp / n) * odds


def dca(
    y: list[float],
    models: dict[str, list[float]],
    thresholds: list[float],
) -> dict:
    """Compute net benefit and net interventions avoided across thresholds."""
    if not models:
        raise DataError("at least one model probability column is required")
    n = len(y)
    _validate(y, models, n)
    events = int(sum(y))
    prevalence = events / n

    series: dict[str, list[dict]] = {}
    treat_all: list[dict] = []
    for pt in thresholds:
        all_fp = n - events
        nb_all = _net_benefit(events, all_fp, n, pt)
        treat_all.append(
            {
                "threshold": pt,
                "net_benefit": nb_all,
                "net_interventions_avoided": 0.0,
                "tp": events,
                "fp": all_fp,
            }
        )

    for name, values in models.items():
        rows: list[dict] = []
        for pt, all_row in zip(thresholds, treat_all):
            tp = 0
            fp = 0
            for pi, yi in zip(values, y):
                if pi >= pt:
                    if yi == 1.0:
                        tp += 1
                    else:
                        fp += 1
            nb = _net_benefit(tp, fp, n, pt)
            odds = pt / (1.0 - pt)
            nia = (nb - all_row["net_benefit"]) / odds * 100.0
            rows.append(
                {
                    "threshold": pt,
                    "net_benefit": nb,
                    "net_interventions_avoided": nia,
                    "tp": tp,
                    "fp": fp,
                }
            )
        series[name] = rows

    eps = 1e-12
    gaps = [b - a for a, b in zip(thresholds, thresholds[1:]) if b > a]
    gap_tolerance = 1.5 * min(gaps) if gaps else 0.0
    summaries: dict[str, dict] = {}
    for name, rows in series.items():
        winning = [
            row["threshold"]
            for row, all_row in zip(rows, treat_all)
            if row["net_benefit"] > all_row["net_benefit"] + eps
            and row["net_benefit"] > eps
        ]
        summaries[name] = {
            "n_thresholds_above_both": len(winning),
            "low": winning[0] if winning else None,
            "high": winning[-1] if winning else None,
            "ranges": _contiguous_ranges(winning, gap_tolerance),
            "max_net_benefit": max(row["net_benefit"] for row in rows),
            "max_net_benefit_threshold": max(
                rows, key=lambda row: row["net_benefit"]
            )["threshold"],
        }

    return {
        "n": n,
        "events": events,
        "non_events": n - events,
        "prevalence": prevalence,
        "thresholds": thresholds,
        "models": series,
        "treat_all": treat_all,
        "treat_none": [
            {"threshold": pt, "net_benefit": 0.0, "net_interventions_avoided": 0.0}
            for pt in thresholds
        ],
        "summary": summaries,
        "threshold_rule": "treat when predicted probability >= threshold",
    }


def _contiguous_ranges(values: list[float], gap_tolerance: float) -> list[list[float]]:
    if not values:
        return []
    ranges = [[values[0], values[0]]]
    for value in values[1:]:
        if value - ranges[-1][1] <= gap_tolerance + 1e-12:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return ranges
