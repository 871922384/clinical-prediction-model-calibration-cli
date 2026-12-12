"""Reclassification metrics: continuous and categorical NRI, IDI, and dAUC.

References
----------
Pencina MJ, D'Agostino RB Sr, D'Agostino RB Jr, Vasan RS.  Evaluating the
added predictive ability of a new risk marker.  Stat Med 2008;27:157-172.

Pencina MJ, D'Agostino RB Sr, Steyerberg EW.  Extensions of net
reclassification improvement calculations to measure usefulness of new
biomarkers.  Stat Med 2011;30:11-21.
"""

from __future__ import annotations

import bisect
import math

from ._stats import mean, two_sided_normal_p, variance, z_for_level
from .calibration import delong_paired
from .io import DataError


def _validate(
    y: list[float], old: list[float], new: list[float]
) -> tuple[int, int, int]:
    n = len(y)
    if len(old) != n or len(new) != n:
        raise DataError("outcome and probability columns have different lengths")
    if n < 4:
        raise DataError("at least 4 records are required for reclassification analysis")
    for index, value in enumerate(y, start=1):
        if value not in (0.0, 1.0):
            raise DataError(f"y: value {value!r} at record {index} is not 0/1")
    for label, values in (("p_old", old), ("p_new", new)):
        for index, value in enumerate(values, start=1):
            if not 0.0 < value < 1.0:
                raise DataError(
                    f"{label}: value {value!r} at record {index} is outside (0, 1)"
                )
    events = int(sum(y))
    if events == 0 or events == n:
        raise DataError("reclassification requires both events and non-events")
    return n, events, n - events


def _component_summary(
    values: list[float], n: int, zcrit: float
) -> dict:
    estimate = mean(values)
    if n >= 2:
        se = math.sqrt(variance(values) / n)
    else:
        se = None
    if se is not None and se > 0:
        z = estimate / se
        p_value = two_sided_normal_p(z)
        low = estimate - zcrit * se
        high = estimate + zcrit * se
    else:
        z = None
        p_value = None
        low = None
        high = None
    return {
        "estimate": estimate,
        "se": se,
        "z": z,
        "p_value": p_value,
        "ci_low": low,
        "ci_high": high,
    }


def _movement(old: list[float], new: list[float]) -> list[int]:
    """+1 for an increase, -1 for a decrease, 0 for no change."""
    out: list[int] = []
    for a, b in zip(old, new):
        if b > a:
            out.append(1)
        elif b < a:
            out.append(-1)
        else:
            out.append(0)
    return out


def continuous_nri(
    y: list[float], old: list[float], new: list[float], ci_level: float = 0.95
) -> dict:
    n, events, non_events = _validate(y, old, new)
    zcrit = z_for_level(ci_level)
    movement = _movement(old, new)
    m_events = [m for m, t in zip(movement, y) if t == 1.0]
    m_non = [m for m, t in zip(movement, y) if t == 0.0]

    plus = _component_summary(m_events, events, zcrit)
    minus = _component_summary([-m for m in m_non], non_events, zcrit)

    total = plus["estimate"] + minus["estimate"]
    if plus["se"] is not None and minus["se"] is not None:
        se = math.sqrt(plus["se"] ** 2 + minus["se"] ** 2)
        z = total / se if se > 0 else None
        p_value = two_sided_normal_p(z) if z is not None else None
        low = total - zcrit * se
        high = total + zcrit * se
    else:
        se = z = p_value = low = high = None

    return {
        "nri_plus": plus["estimate"],
        "nri_minus": minus["estimate"],
        "nri": total,
        "se_plus": plus["se"],
        "se_minus": minus["se"],
        "se": se,
        "z": z,
        "p_value": p_value,
        "ci_low": low,
        "ci_high": high,
        "up_events": sum(1 for m in m_events if m == 1),
        "down_events": sum(1 for m in m_events if m == -1),
        "up_non_events": sum(1 for m in m_non if m == 1),
        "down_non_events": sum(1 for m in m_non if m == -1),
        "ci_level": ci_level,
    }


def _category_index(p: float, cutoffs: list[float]) -> int:
    """Right-closed risk categories: (0,c1], (c1,c2], ..., (ck,1)."""
    return bisect.bisect_left(cutoffs, p)


def _category_label(index: int, cutoffs: list[float]) -> str:
    lower = 0.0 if index == 0 else cutoffs[index - 1]
    upper = 1.0 if index == len(cutoffs) else cutoffs[index]
    return f"({lower:g}, {upper:g}]"


def _table(
    old_idx: list[int], new_idx: list[int], k: int
) -> dict:
    counts = [[0 for _ in range(k)] for _ in range(k)]
    for a, b in zip(old_idx, new_idx):
        counts[a][b] += 1
    return {"counts": counts, "total": len(old_idx)}


def categorical_nri(
    y: list[float],
    old: list[float],
    new: list[float],
    cutoffs: list[float],
    ci_level: float = 0.95,
) -> dict:
    n, events, non_events = _validate(y, old, new)
    if not cutoffs:
        raise DataError("categorical NRI requires at least one cutoff")
    cutoffs = sorted(set(cutoffs))
    for value in cutoffs:
        if not 0.0 < value < 1.0:
            raise DataError(f"cutoff {value!r} is outside (0, 1)")
    zcrit = z_for_level(ci_level)
    k = len(cutoffs) + 1

    old_idx = [_category_index(p, cutoffs) for p in old]
    new_idx = [_category_index(p, cutoffs) for p in new]
    movement = [b - a for a, b in zip(old_idx, new_idx)]
    movement = [1 if m > 0 else (-1 if m < 0 else 0) for m in movement]

    m_events = [m for m, t in zip(movement, y) if t == 1.0]
    m_non = [m for m, t in zip(movement, y) if t == 0.0]
    plus = _component_summary(m_events, events, zcrit)
    minus = _component_summary([-m for m in m_non], non_events, zcrit)

    total = plus["estimate"] + minus["estimate"]
    if plus["se"] is not None and minus["se"] is not None:
        se = math.sqrt(plus["se"] ** 2 + minus["se"] ** 2)
        z = total / se if se > 0 else None
        p_value = two_sided_normal_p(z) if z is not None else None
        low = total - zcrit * se
        high = total + zcrit * se
    else:
        se = z = p_value = low = high = None

    e_old = [i for i, t in zip(old_idx, y) if t == 1.0]
    e_new = [i for i, t in zip(new_idx, y) if t == 1.0]
    n_old = [i for i, t in zip(old_idx, y) if t == 0.0]
    n_new = [i for i, t in zip(new_idx, y) if t == 0.0]

    return {
        "cutoffs": cutoffs,
        "categories": [_category_label(i, cutoffs) for i in range(k)],
        "nri_plus": plus["estimate"],
        "nri_minus": minus["estimate"],
        "nri": total,
        "se_plus": plus["se"],
        "se_minus": minus["se"],
        "se": se,
        "z": z,
        "p_value": p_value,
        "ci_low": low,
        "ci_high": high,
        "up_events": sum(1 for m in m_events if m == 1),
        "down_events": sum(1 for m in m_events if m == -1),
        "up_non_events": sum(1 for m in m_non if m == 1),
        "down_non_events": sum(1 for m in m_non if m == -1),
        "tables": {
            "events": _table(e_old, e_new, k),
            "non_events": _table(n_old, n_new, k),
        },
        "ci_level": ci_level,
    }


def idi(
    y: list[float], old: list[float], new: list[float], ci_level: float = 0.95
) -> dict:
    n, events, non_events = _validate(y, old, new)
    zcrit = z_for_level(ci_level)

    old_events = [p for p, t in zip(old, y) if t == 1.0]
    old_non = [p for p, t in zip(old, y) if t == 0.0]
    new_events = [p for p, t in zip(new, y) if t == 1.0]
    new_non = [p for p, t in zip(new, y) if t == 0.0]

    slope_old = mean(old_events) - mean(old_non)
    slope_new = mean(new_events) - mean(new_non)
    estimate = slope_new - slope_old

    diffs = [b - a for a, b in zip(old, new)]
    d_events = [d for d, t in zip(diffs, y) if t == 1.0]
    d_non = [d for d, t in zip(diffs, y) if t == 0.0]
    if events >= 2 and non_events >= 2:
        se = math.sqrt(variance(d_events) / events + variance(d_non) / non_events)
    else:
        se = None
    if se is not None and se > 0:
        z = estimate / se
        p_value = two_sided_normal_p(z)
        low = estimate - zcrit * se
        high = estimate + zcrit * se
    else:
        z = p_value = low = high = None

    relative = estimate / slope_old if slope_old != 0 else None
    return {
        "idi": estimate,
        "slope_old": slope_old,
        "slope_new": slope_new,
        "relative_idi": relative,
        "se": se,
        "z": z,
        "p_value": p_value,
        "ci_low": low,
        "ci_high": high,
        "ci_level": ci_level,
    }


def reclassification(
    y: list[float],
    old: list[float],
    new: list[float],
    *,
    cutoffs: list[float] | None = None,
    ci_level: float = 0.95,
) -> dict:
    """Full reclassification analysis."""
    n, events, non_events = _validate(y, old, new)
    result: dict = {
        "n": n,
        "events": events,
        "non_events": non_events,
        "prevalence": events / n,
        "ci_level": ci_level,
        "continuous_nri": continuous_nri(y, old, new, ci_level),
        "idi": idi(y, old, new, ci_level),
        "dauc": delong_paired(y, old, new),
        "categorical_nri": None,
        "warnings": [],
    }
    if cutoffs:
        result["categorical_nri"] = categorical_nri(y, old, new, cutoffs, ci_level)
        if result["categorical_nri"]["nri"] == 0.0:
            result["warnings"].append(
                "no records changed risk category; categorical NRI is zero by construction"
            )
    return result
