"""Calibration analysis for binary clinical prediction models.

The estimator definitions are documented in the README.  In brief:

* calibration-in-the-large: logistic model with ``logit(p)`` as an offset
* weak calibration: ``logit P(Y=1) = a + b * logit(p)`` fitted by MLE
* O/E: total observed events over total expected events, log-scale CI
* Brier, scaled Brier (Brier skill score against the prevalence model)
* Spiegelhalter's z-test for calibration
* binned calibration curve with linear interpolation for ICI / E50 / E90 / Emax
* Hosmer-Lemeshow C statistic on quantile groups
* DeLong (1988) variance for the AUC
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from ._stats import (
    FitError,
    Z_95,
    chi2_sf,
    covariance,
    fit_logistic,
    logit,
    mean,
    midranks,
    quantile,
    quantile_type7,
    two_sided_normal_p,
    unique_sorted,
    variance,
    z_for_level,
)
from .io import DataError

CALIBRATION_CURVE_METHOD = (
    "quantile-grouped means with piecewise-linear interpolation and constant "
    "extrapolation beyond the first/last group"
)


@dataclass
class Bin:
    index: int
    n: int
    p_min: float
    p_max: float
    mean_predicted: float
    observed_events: float
    expected_events: float

    @property
    def observed_rate(self) -> float:
        return self.observed_events / self.n

    @property
    def wilson_low(self) -> float:
        return wilson_interval(int(self.observed_events), self.n)[0]

    @property
    def wilson_high(self) -> float:
        return wilson_interval(int(self.observed_events), self.n)[1]

    def as_dict(self) -> dict:
        low, high = wilson_interval(int(self.observed_events), self.n)
        return {
            "index": self.index,
            "n": self.n,
            "p_min": self.p_min,
            "p_max": self.p_max,
            "mean_predicted": self.mean_predicted,
            "observed_rate": self.observed_rate,
            "observed_events": self.observed_events,
            "expected_events": self.expected_events,
            "wilson_low": low,
            "wilson_high": high,
        }


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    z2 = z * z
    denom = n + z2
    centre = (successes + z2 / 2.0) / denom
    half = (z / denom) * math.sqrt(successes * (n - successes) / n + z2 / 4.0)
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def _validate(p: list[float], y: list[float]) -> None:
    if len(p) != len(y):
        raise DataError("predicted probabilities and outcomes have different lengths")
    if len(p) < 5:
        raise DataError("at least 5 records are required for calibration analysis")
    for index, value in enumerate(p, start=1):
        if not 0.0 < value < 1.0:
            raise DataError(
                f"p: value {value!r} at record {index} is outside (0, 1); "
                "calibration requires strictly interior probabilities"
            )
    for index, value in enumerate(y, start=1):
        if value not in (0.0, 1.0):
            raise DataError(f"y: value {value!r} at record {index} is not 0/1")
    events = int(sum(y))
    if events == 0 or events == len(y):
        raise DataError(
            "calibration requires both events and non-events; the outcome is constant"
        )


def quantile_breaks(values: list[float], groups: int) -> list[float]:
    """Unique type-7 quantile breaks (at least 3 breaks for 2 groups)."""
    if groups < 2:
        raise DataError("groups must be at least 2")
    groups = min(groups, len(values))
    ordered = sorted(values)
    breaks = unique_sorted(
        [quantile_type7(ordered, i / groups) for i in range(groups + 1)]
    )
    if len(breaks) < 3:
        raise DataError(
            "too few distinct predicted probabilities to form calibration groups"
        )
    return breaks


def group_index(value: float, inner_breaks: list[float]) -> int:
    """R ``cut(..., include.lowest=TRUE)``-style assignment to (lo, hi] bins."""
    return bisect.bisect_left(inner_breaks, value)


def binned_curve(
    p: list[float], y: list[float], groups: int
) -> tuple[list[Bin], list[str]]:
    breaks = quantile_breaks(p, groups)
    inner = breaks[1:-1]
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(len(breaks) - 1)]
    for pi, yi in zip(p, y):
        buckets[group_index(pi, inner)].append((pi, yi))
    bins: list[Bin] = []
    warnings: list[str] = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        ps = [b[0] for b in bucket]
        ys = [b[1] for b in bucket]
        bins.append(
            Bin(
                index=index,
                n=len(bucket),
                p_min=min(ps),
                p_max=max(ps),
                mean_predicted=mean(ps),
                observed_events=math.fsum(ys),
                expected_events=math.fsum(ps),
            )
        )
    requested = min(groups, len(p))
    if len(bins) < requested:
        warnings.append(
            f"requested {requested} groups but tied predictions produced "
            f"{len(bins)} non-empty groups"
        )
    return bins, warnings


def _interp_constant(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    j = bisect.bisect_right(xs, x)
    x0, x1 = xs[j - 1], xs[j]
    y0, y1 = ys[j - 1], ys[j]
    if x1 == x0:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def calibration_error(p: list[float], bins: list[Bin]) -> dict:
    """ICI, E50, E90 and Emax from the documented binned curve."""
    xs = [b.mean_predicted for b in bins]
    ys = [b.observed_rate for b in bins]
    deviations = [abs(_interp_constant(pi, xs, ys) - pi) for pi in p]
    return {
        "method": CALIBRATION_CURVE_METHOD,
        "ici": mean(deviations),
        "e50": quantile(deviations, 0.50),
        "e90": quantile(deviations, 0.90),
        "emax": max(deviations),
    }


def delong(y: list[float], scores: list[float]) -> dict:
    """AUC with DeLong (1988) variance, SE and 95% CI."""
    n1 = int(sum(y))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise DataError("AUC requires at least one event and one non-event")
    pooled = midranks(scores)
    pos_scores = [s for s, t in zip(scores, y) if t == 1.0]
    neg_scores = [s for s, t in zip(scores, y) if t == 0.0]
    pos_ranks = midranks(pos_scores)
    neg_ranks = midranks(neg_scores)

    s10: list[float] = []
    k = 0
    for i, t in enumerate(y):
        if t == 1.0:
            s10.append((pooled[i] - pos_ranks[k]) / n0)
            k += 1
    s01: list[float] = []
    k = 0
    for i, t in enumerate(y):
        if t == 0.0:
            s01.append(1.0 - (pooled[i] - neg_ranks[k]) / n1)
            k += 1

    auc = mean(s10)
    se = None
    ci_low = None
    ci_high = None
    if n1 >= 2 and n0 >= 2:
        var = variance(s10) / n1 + variance(s01) / n0
        se = math.sqrt(var)
        ci_low = max(0.0, auc - Z_95 * se)
        ci_high = min(1.0, auc + Z_95 * se)
    return {
        "auc": auc,
        "se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_events": n1,
        "n_non_events": n0,
        "components_events": s10,
        "components_non_events": s01,
    }


def delong_paired(y: list[float], scores_a: list[float], scores_b: list[float]) -> dict:
    """Paired DeLong comparison of two AUCs on the same records."""
    if len(y) != len(scores_a) or len(y) != len(scores_b):
        raise DataError("paired DeLong requires equal-length score vectors")
    a = delong(y, scores_a)
    b = delong(y, scores_b)
    if a["se"] is None or b["se"] is None:
        raise DataError("paired DeLong requires at least two events and two non-events")
    s10a, s10b = a["components_events"], b["components_events"]
    s01a, s01b = a["components_non_events"], b["components_non_events"]
    n1 = a["n_events"]
    n0 = a["n_non_events"]
    cov = covariance(s10a, s10b) / n1 + covariance(s01a, s01b) / n0
    var_diff = a["se"] ** 2 + b["se"] ** 2 - 2.0 * cov
    var_diff = max(var_diff, 0.0)
    se_diff = math.sqrt(var_diff)
    delta = b["auc"] - a["auc"]
    z = delta / se_diff if se_diff > 0 else None
    p_value = two_sided_normal_p(z) if z is not None else None
    ci_low = delta - Z_95 * se_diff
    ci_high = delta + Z_95 * se_diff
    return {
        "auc_a": a["auc"],
        "auc_b": b["auc"],
        "delta": delta,
        "se": se_diff,
        "z": z,
        "p_value": p_value,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "covariance": cov,
        "auc_a_detail": {k: v for k, v in a.items() if not k.startswith("components")},
        "auc_b_detail": {k: v for k, v in b.items() if not k.startswith("components")},
    }


def calibrate(
    p: list[float],
    y: list[float],
    *,
    groups: int = 10,
    ci_level: float = 0.95,
) -> dict:
    """Run the full calibration analysis."""
    _validate(p, y)
    zcrit = z_for_level(ci_level)
    n = len(p)
    events = int(sum(y))
    non_events = n - events
    prevalence = events / n
    warnings: list[str] = []

    lp = [logit(v) for v in p]

    # Calibration-in-the-large: y ~ offset(logit p) + intercept.
    try:
        citl_beta, citl_cov, _ = fit_logistic([[1.0] for _ in p], y, offset=lp)
    except FitError as exc:
        raise DataError(f"calibration-in-the-large failed: {exc}") from exc
    citl = citl_beta[0]
    citl_se = math.sqrt(citl_cov[0][0])
    citl_z = citl / citl_se if citl_se > 0 else None

    # Weak calibration: y ~ a + b * logit(p).
    try:
        weak_beta, weak_cov, _ = fit_logistic([[1.0, v] for v in lp], y)
    except FitError as exc:
        raise DataError(f"weak calibration fit failed: {exc}") from exc
    intercept, slope = weak_beta
    intercept_se = math.sqrt(weak_cov[0][0])
    slope_se = math.sqrt(weak_cov[1][1])
    slope_z = (slope - 1.0) / slope_se if slope_se > 0 else None
    intercept_z = intercept / intercept_se if intercept_se > 0 else None

    observed = math.fsum(y)
    expected = math.fsum(p)
    oe = observed / expected if expected > 0 else None
    if observed > 0 and oe is not None:
        log_se = 1.0 / math.sqrt(observed)
        oe_low = oe * math.exp(-zcrit * log_se)
        oe_high = oe * math.exp(zcrit * log_se)
    else:
        oe_low = None
        oe_high = None

    brier = math.fsum((pi - yi) ** 2 for pi, yi in zip(p, y)) / n
    brier_null = prevalence * (1.0 - prevalence)
    scaled_brier = 1.0 - brier / brier_null if brier_null > 0 else None

    sp_num = math.fsum((yi - pi) * (1.0 - 2.0 * pi) for pi, yi in zip(p, y))
    sp_den = math.sqrt(
        math.fsum(pi * (1.0 - pi) * (1.0 - 2.0 * pi) ** 2 for pi in p)
    )
    spiegel_z = sp_num / sp_den if sp_den > 0 else None

    bins, bin_warnings = binned_curve(p, y, groups)
    warnings.extend(bin_warnings)
    curve = calibration_error(p, bins)

    hl_chi2 = 0.0
    hl_terms = []
    for b in bins:
        denom = b.expected_events * (1.0 - b.expected_events / b.n)
        term = (b.observed_events - b.expected_events) ** 2 / denom if denom > 0 else 0.0
        hl_chi2 += term
        hl_terms.append(
            {
                "group": b.index,
                "n": b.n,
                "observed": b.observed_events,
                "expected": b.expected_events,
                "term": term,
            }
        )
    hl_df = len(bins) - 2
    hl_p = chi2_sf(hl_chi2, hl_df) if hl_df >= 1 else None
    if hl_df < 1:
        warnings.append("Hosmer-Lemeshow p-value undefined with fewer than 3 groups")

    auc = delong(y, p)
    if auc["se"] is None:
        warnings.append("AUC confidence interval undefined (fewer than 2 events or non-events)")

    return {
        "n": n,
        "events": events,
        "non_events": non_events,
        "prevalence": prevalence,
        "ci_level": ci_level,
        "citl": {
            "intercept": citl,
            "se": citl_se,
            "ci_low": citl - zcrit * citl_se,
            "ci_high": citl + zcrit * citl_se,
            "z": citl_z,
            "p_value": two_sided_normal_p(citl_z) if citl_z is not None else None,
        },
        "weak_calibration": {
            "intercept": intercept,
            "slope": slope,
            "se_intercept": intercept_se,
            "se_slope": slope_se,
            "ci_intercept_low": intercept - zcrit * intercept_se,
            "ci_intercept_high": intercept + zcrit * intercept_se,
            "ci_slope_low": slope - zcrit * slope_se,
            "ci_slope_high": slope + zcrit * slope_se,
            "intercept_z": intercept_z,
            "intercept_p_value": two_sided_normal_p(intercept_z)
            if intercept_z is not None
            else None,
            "slope_z": slope_z,
            "slope_p_value": two_sided_normal_p(slope_z) if slope_z is not None else None,
        },
        "oe_ratio": {
            "observed": observed,
            "expected": expected,
            "ratio": oe,
            "ci_low": oe_low,
            "ci_high": oe_high,
            "ci_method": "log-scale normal interval with SE = 1/sqrt(observed)",
        },
        "brier": {
            "brier": brier,
            "brier_null": brier_null,
            "scaled_brier": scaled_brier,
        },
        "spiegelhalter": {
            "z": spiegel_z,
            "p_value": two_sided_normal_p(spiegel_z)
            if spiegel_z is not None
            else None,
        },
        "auc": {k: v for k, v in auc.items() if not k.startswith("components")},
        "calibration_error": {k: v for k, v in curve.items()},
        "bins": [b.as_dict() for b in bins],
        "hosmer_lemeshow": {
            "chi2": hl_chi2,
            "df": hl_df,
            "p_value": hl_p,
            "groups": len(bins),
            "terms": hl_terms,
        },
        "warnings": warnings,
    }
