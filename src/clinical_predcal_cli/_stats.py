"""Numerical primitives for :mod:`clinical_predcal_cli`.

Everything here is pure Python standard library.  The routines are written for
the sample sizes seen in clinical prediction-model validation studies
(hundreds to tens of thousands of records), not for large-scale array work.

Conventions
-----------
* Probabilities are validated to lie strictly inside ``(0, 1)``; the logit is
  never evaluated at the boundary.
* Logistic models are fitted by Newton-Raphson (equivalently IRLS) on the
  log-likelihood until ``max |delta beta| < 1e-13`` or 200 iterations.
* Ties are handled with midranks (average ranks), matching R's ``rank()``.
* Quantiles use R's default type-7 definition.
"""

from __future__ import annotations

import math
from statistics import NormalDist

_NORMAL = NormalDist()

#: Two-sided 95% normal quantile, 1.959963984540054.
Z_95 = _NORMAL.inv_cdf(0.975)


def z_for_level(level: float) -> float:
    """Two-sided normal quantile for a confidence level (e.g. 0.95)."""
    if not 0.0 < level < 1.0:
        raise ValueError("confidence level must be in (0, 1)")
    return _NORMAL.inv_cdf(1.0 - (1.0 - level) / 2.0)


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    """Log-odds of a probability strictly inside (0, 1)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"probability must be in (0, 1), got {p!r}")
    return math.log(p / (1.0 - p))


def norm_sf(z: float) -> float:
    """Upper tail of the standard normal distribution."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def two_sided_normal_p(z: float) -> float:
    """Two-sided p-value for a standard normal statistic."""
    return math.erfc(abs(z) / math.sqrt(2.0))


# ---------------------------------------------------------------------------
# Chi-square upper tail (regularised incomplete gamma)
# ---------------------------------------------------------------------------


def _gamma_series(a: float, x: float) -> float:
    """Lower regularised incomplete gamma P(a, x) by series expansion."""
    gln = math.lgamma(a)
    if x <= 0.0:
        return 0.0
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(1000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-16:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_continued_fraction(a: float, x: float) -> float:
    """Upper regularised incomplete gamma Q(a, x) by Lentz's method."""
    gln = math.lgamma(a)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: float) -> float:
    """Survival function of the chi-square distribution."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    xx = x / 2.0
    if xx < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_series(a, xx)))
    return max(0.0, min(1.0, _gamma_continued_fraction(a, xx)))


# ---------------------------------------------------------------------------
# Descriptive helpers
# ---------------------------------------------------------------------------


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of an empty sequence")
    return math.fsum(values) / len(values)


def variance(values: list[float], ddof: int = 1) -> float:
    """Sample variance with denominator ``n - ddof`` (R's ``var`` default)."""
    n = len(values)
    if n - ddof <= 0:
        raise ValueError("not enough observations for variance")
    m = mean(values)
    return math.fsum((v - m) ** 2 for v in values) / (n - ddof)


def covariance(xs: list[float], ys: list[float], ddof: int = 1) -> float:
    if len(xs) != len(ys):
        raise ValueError("covariance requires paired sequences")
    n = len(xs)
    if n - ddof <= 0:
        raise ValueError("not enough observations for covariance")
    mx = mean(xs)
    my = mean(ys)
    return math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - ddof)


def quantile_type7(sorted_values: list[float], prob: float) -> float:
    """R's default (type 7) sample quantile on already sorted data."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("quantile of an empty sequence")
    if n == 1:
        return sorted_values[0]
    if not 0.0 <= prob <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    h = (n - 1) * prob
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo])


def quantile(values: list[float], prob: float) -> float:
    return quantile_type7(sorted(values), prob)


def midranks(values: list[float]) -> list[float]:
    """Ranks with ties replaced by their average, in input order."""
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def unique_sorted(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v != out[-1]:
            out.append(v)
    return out


# ---------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------


class FitError(RuntimeError):
    """Raised when a logistic model cannot be fitted reliably."""


def _solve_symmetric(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a small symmetric positive-definite system by Cholesky."""
    k = len(rhs)
    lower = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1):
            acc = matrix[i][j]
            for m in range(j):
                acc -= lower[i][m] * lower[j][m]
            if i == j:
                if acc <= 0.0:
                    raise FitError(
                        "information matrix is singular; the model is not "
                        "identifiable (perfect separation or constant input)"
                    )
                lower[i][i] = math.sqrt(acc)
            else:
                lower[i][j] = acc / lower[j][j]
    y = [0.0] * k
    for i in range(k):
        acc = rhs[i]
        for m in range(i):
            acc -= lower[i][m] * y[m]
        y[i] = acc / lower[i][i]
    x = [0.0] * k
    for i in range(k - 1, -1, -1):
        acc = y[i]
        for m in range(i + 1, k):
            acc -= lower[m][i] * x[m]
        x[i] = acc / lower[i][i]
    return x


def _inverse_symmetric(matrix: list[list[float]]) -> list[list[float]]:
    k = len(matrix)
    columns = []
    for j in range(k):
        unit = [0.0] * k
        unit[j] = 1.0
        columns.append(_solve_symmetric(matrix, unit))
    return [[columns[j][i] for j in range(k)] for i in range(k)]


def fit_logistic(
    rows: list[list[float]],
    y: list[float],
    offset: list[float] | None = None,
    *,
    max_iter: int = 200,
    tol: float = 1e-13,
) -> tuple[list[float], list[list[float]], int]:
    """Fit a logistic model by Newton-Raphson.

    Parameters
    ----------
    rows : design matrix without the intercept column unless included
    y : binary outcomes
    offset : optional fixed linear predictor (used for CITL)

    Returns
    -------
    (beta, covariance, iterations)
    """
    n = len(y)
    k = len(rows[0])
    if len(rows) != n:
        raise FitError("design matrix and outcome length differ")
    off = offset if offset is not None else [0.0] * n
    beta = [0.0] * k

    for iteration in range(1, max_iter + 1):
        gradient = [0.0] * k
        info = [[0.0] * k for _ in range(k)]
        for i in range(n):
            eta = off[i]
            for j in range(k):
                eta += rows[i][j] * beta[j]
            mu = sigmoid(eta)
            w = mu * (1.0 - mu)
            resid = y[i] - mu
            for j in range(k):
                gradient[j] += rows[i][j] * resid
            if w > 0.0:
                for j in range(k):
                    wj = w * rows[i][j]
                    for m in range(j + 1):
                        info[j][m] += wj * rows[i][m]
        for j in range(k):
            for m in range(j + 1, k):
                info[j][m] = info[m][j]

        try:
            delta = _solve_symmetric(info, gradient)
        except FitError:
            raise
        for j in range(k):
            beta[j] += delta[j]
        if max(abs(d) for d in delta) < tol:
            break
        if not all(math.isfinite(b) for b in beta):
            raise FitError("logistic fit diverged (non-finite coefficients)")
    else:
        raise FitError("logistic fit did not converge in 200 iterations")

    # Recompute the information matrix at the final estimates.
    info = [[0.0] * k for _ in range(k)]
    for i in range(n):
        eta = off[i]
        for j in range(k):
            eta += rows[i][j] * beta[j]
        mu = sigmoid(eta)
        w = mu * (1.0 - mu)
        if w <= 0.0:
            continue
        for j in range(k):
            wj = w * rows[i][j]
            for m in range(j + 1):
                info[j][m] += wj * rows[i][m]
    for j in range(k):
        for m in range(j + 1, k):
            info[j][m] = info[m][j]
    covariance = _inverse_symmetric(info)
    return beta, covariance, iteration
