"""R code generation for reproducible cross-checks with rms / pROC / dcurves."""

from __future__ import annotations

import json


def _r_string(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=True)


def _r_name(value: str) -> str:
    return f"d[[{_r_string(value)}]]"


def calibration_r_code(
    path: str, p_col: str, y_col: str, groups: int = 10
) -> str:
    return f"""# Reproducible R equivalent of `clinical-predcal calibration`
# Requires: rms, pROC
library(rms)
library(pROC)

d <- read.csv({_r_string(path)})
p <- {_r_name(p_col)}
y <- {_r_name(y_col)}
stopifnot(all(p > 0 & p < 1), all(y %in% c(0, 1)))

# Calibration-in-the-large: intercept with slope fixed at 1
fit_citl <- glm(y ~ 1, family = binomial(), offset = qlogis(p))
cbind(estimate = coef(fit_citl), confint.default(fit_citl))

# Weak calibration: y ~ a + b * logit(p); b = 1 tests perfect slope
fit_weak <- glm(y ~ qlogis(p), family = binomial())
cbind(estimate = coef(fit_weak), confint.default(fit_weak))
summary(fit_weak)$coefficients

# Discrimination: AUC with DeLong variance and 95% CI
r <- roc(y, p, quiet = TRUE)
c(auc = as.numeric(auc(r)), se_delong = sqrt(var(r)))
ci.auc(r, method = "delong")

# Brier score, scaled Brier, Spiegelhalter z, Hosmer-Lemeshow,
# and (loess-based) ICI / E50 / E90 / Emax
val.prob(p, y, pl = FALSE)

# Observed / expected ratio
c(observed = sum(y), expected = sum(p), oe = sum(y) / sum(p))

# Grouped calibration table (quantile groups, type-7 breaks)
breaks <- unique(quantile(p, probs = seq(0, 1, length.out = {groups + 1}), type = 7))
g <- cut(p, breaks, include.lowest = TRUE)
data.frame(group = levels(g), n = as.numeric(table(g)),
           observed = as.numeric(tapply(y, g, sum)),
           expected = as.numeric(tapply(p, g, sum)))
"""


def dca_r_code(
    path: str,
    y_col: str,
    models: list[str],
    thresholds: list[float],
    step: float | None = None,
) -> str:
    rhs = " + ".join(f"`{name}`" for name in models)
    if step is not None:
        threshold_expr = f"seq({min(thresholds)}, {max(thresholds)}, by = {step})"
    else:
        threshold_expr = "c(" + ", ".join(f"{value:g}" for value in thresholds) + ")"
    return f"""# Reproducible R equivalent of `clinical-predcal dca`
# Requires: dcurves
library(dcurves)

d <- read.csv({_r_string(path)})
d$.outcome <- {_r_name(y_col)}
for (name in c({", ".join(_r_string(m) for m in models)})) {{
  d[[name]] <- as.numeric(d[[name]])
}}

dca(.outcome ~ {rhs}, data = d,
    thresholds = {threshold_expr})

# Net benefit at a single threshold, without dcurves:
# nb <- function(y, p, pt) mean(p >= pt & y == 1) -
#   mean(p >= pt & y == 0) * (pt / (1 - pt))
"""


def reclassification_r_code(
    path: str, y_col: str, old_col: str, new_col: str, cutoffs: list[float] | None
) -> str:
    cutoff_text = ", ".join(f"{value:g}" for value in (cutoffs or []))
    cutoff_call = (
        f"c(0, {cutoff_text}, 1)" if cutoffs else "c(0, 1)  # continuous NRI"
    )
    return f"""# Reproducible R equivalent of `clinical-predcal reclassification`
# Requires: PredictABEL, pROC
library(PredictABEL)
library(pROC)

d <- read.csv({_r_string(path)})
y <- {_r_name(y_col)}
p_old <- {_r_name(old_col)}
p_new <- {_r_name(new_col)}

# Categorical (or continuous, with cutoff = c(0, 1)) NRI and IDI.
# cOutcome expects the column index of the outcome in `data`.
reclassification(data = d, cOutcome = match({_r_string(y_col)}, names(d)),
                 predrisk1 = p_old, predrisk2 = p_new,
                 cutoff = {cutoff_call})

# Paired DeLong test for the difference in AUC
r1 <- roc(y, p_old, quiet = TRUE)
r2 <- roc(y, p_new, quiet = TRUE)
roc.test(r1, r2, method = "delong")
"""


def readme_snippet() -> str:
    return (
        "# In R 4.6.1, the equivalents used for verification are:\n"
        "# glm(), pROC::roc()/var(), rms::val.prob(), dcurves::dca(),\n"
        "# PredictABEL::reclassification().\n"
    )
