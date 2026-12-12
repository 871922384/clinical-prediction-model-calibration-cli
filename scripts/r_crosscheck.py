#!/usr/bin/env python3
"""Independent numerical cross-check of clinical-predcal against R 4.6.1.

The script builds deterministic synthetic fixtures, evaluates them with the
Python package, evaluates the same estimands with R (base ``glm``, ``pROC``,
and explicit formulas), and reports the maximum absolute difference.

Usage::

    python3 scripts/r_crosscheck.py [--write-doc] [--tolerance 1e-10]

Exit status is non-zero when R is unavailable, a metric is missing, or any
difference exceeds the tolerance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_predcal_cli.calibration import calibrate, delong, delong_paired  # noqa: E402
from clinical_predcal_cli.dca import dca, threshold_grid  # noqa: E402
from clinical_predcal_cli.reclassification import (  # noqa: E402
    categorical_nri,
    continuous_nri,
    idi,
)

FIXTURE_GROUPS = 10
DCA_THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.50]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _fixtures(directory: Path) -> dict[str, Path]:
    rng = random.Random(20240612)
    cal_rows = []
    for _ in range(420):
        x = rng.gauss(0.0, 1.0)
        p = min(0.985, max(0.015, _sigmoid(-0.35 + 0.95 * x + rng.gauss(0.0, 0.12))))
        y = 1 if rng.random() < _sigmoid(-0.25 + 1.10 * math.log(p / (1 - p))) else 0
        cal_rows.append((p, y))
    cal_path = directory / "calibration.csv"
    with cal_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["p", "y"])
        for p, y in cal_rows:
            writer.writerow([f"{p:.12f}", y])

    rec_rows = []
    for _ in range(520):
        x = rng.gauss(0.0, 1.0)
        y = 1 if rng.random() < _sigmoid(-0.30 + 1.05 * x) else 0
        old = min(0.985, max(0.015, _sigmoid(-0.55 + 0.70 * x + rng.gauss(0.0, 0.45))))
        new = min(0.985, max(0.015, _sigmoid(-0.32 + 1.02 * x + rng.gauss(0.0, 0.16))))
        rec_rows.append((y, old, new))
    rec_path = directory / "reclassification.csv"
    with rec_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y", "p_old", "p_new"])
        for y, old, new in rec_rows:
            writer.writerow([y, f"{old:.12f}", f"{new:.12f}"])
    return {"calibration": cal_path, "reclassification": rec_path}


def _python_metrics(fixtures: dict[str, Path]) -> dict[str, float]:
    metrics: dict[str, float] = {}

    with fixtures["calibration"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    p = [float(row["p"]) for row in rows]
    y = [float(row["y"]) for row in rows]
    cal = calibrate(p, y, groups=FIXTURE_GROUPS)
    metrics["weak_intercept"] = cal["weak_calibration"]["intercept"]
    metrics["weak_slope"] = cal["weak_calibration"]["slope"]
    metrics["citl_intercept"] = cal["citl"]["intercept"]
    metrics["brier"] = cal["brier"]["brier"]
    metrics["spiegelhalter_z"] = cal["spiegelhalter"]["z"]
    metrics["hl_chi2"] = cal["hosmer_lemeshow"]["chi2"]
    metrics["auc"] = cal["auc"]["auc"]
    metrics["auc_delong_se"] = cal["auc"]["se"]

    dca_result = dca(y, {"m1": p}, DCA_THRESHOLDS)
    for row in dca_result["models"]["m1"]:
        metrics[f"dca_nb_m1_{row['threshold']:.2f}"] = row["net_benefit"]
    for row in dca_result["treat_all"]:
        metrics[f"dca_nb_all_{row['threshold']:.2f}"] = row["net_benefit"]

    with fixtures["reclassification"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    y2 = [float(row["y"]) for row in rows]
    old = [float(row["p_old"]) for row in rows]
    new = [float(row["p_new"]) for row in rows]
    cutoffs = [0.1, 0.2]

    cont = continuous_nri(y2, old, new)
    metrics["nri_continuous"] = cont["nri"]
    metrics["nri_plus"] = cont["nri_plus"]
    metrics["nri_minus"] = cont["nri_minus"]
    metrics["nri_continuous_se"] = cont["se"]

    cat = categorical_nri(y2, old, new, cutoffs)
    metrics["nri_categorical"] = cat["nri"]
    metrics["nri_cat_plus"] = cat["nri_plus"]
    metrics["nri_cat_minus"] = cat["nri_minus"]
    metrics["nri_categorical_se"] = cat["se"]

    idi_result = idi(y2, old, new)
    metrics["idi"] = idi_result["idi"]
    metrics["idi_se"] = idi_result["se"]

    paired = delong_paired(y2, old, new)
    metrics["dauc"] = paired["delta"]
    metrics["dauc_se"] = paired["se"]
    metrics["auc_old"] = paired["auc_a"]
    metrics["auc_new"] = paired["auc_b"]
    return metrics


R_TEMPLATE = r"""
pdf(NULL)  # never write Rplots.pdf into the working tree
cal <- read.csv(CAL_PATH)
p <- cal$p
y <- cal$y

weak <- glm(y ~ qlogis(p), family = binomial())
citl <- glm(y ~ 1, family = binomial(), offset = qlogis(p))

out <- c(
  weak_intercept = unname(coef(weak)[1]),
  weak_slope = unname(coef(weak)[2]),
  citl_intercept = unname(coef(citl)[1]),
  brier = mean((p - y)^2),
  spiegelhalter_z = sum((y - p) * (1 - 2 * p)) /
    sqrt(sum((1 - 2 * p)^2 * p * (1 - p)))
)

breaks <- unique(quantile(p, probs = seq(0, 1, length.out = GROUPS + 1), type = 7))
g <- cut(p, breaks, include.lowest = TRUE)
observed <- as.numeric(tapply(y, g, sum))
expected <- as.numeric(tapply(p, g, sum))
group_n <- as.numeric(table(g))
out["hl_chi2"] <- sum((observed - expected)^2 / (expected * (1 - expected / group_n)))

rank_parts <- function(y, s) {
  n1 <- sum(y)
  n0 <- length(y) - n1
  pooled <- rank(s, ties.method = "average")
  within_pos <- rank(s[y == 1], ties.method = "average")
  within_neg <- rank(s[y == 0], ties.method = "average")
  s10 <- (pooled[y == 1] - within_pos) / n0
  s01 <- 1 - (pooled[y == 0] - within_neg) / n1
  list(auc = mean(s10), s10 = s10, s01 = s01, n1 = n1, n0 = n0,
       se = sqrt(var(s10) / n1 + var(s01) / n0))
}

parts <- rank_parts(y, p)
out["auc"] <- parts$auc
out["auc_delong_se"] <- parts$se
if (requireNamespace("pROC", quietly = TRUE)) {
  r <- pROC::roc(y, p, quiet = TRUE, direction = "<")
  out["auc_proc"] <- as.numeric(pROC::auc(r))
  out["auc_se_proc"] <- sqrt(pROC::var(r))
}

nb <- function(y, p, pt) {
  pos <- p >= pt
  tp <- sum(y[pos] == 1)
  fp <- sum(y[pos] == 0)
  tp / length(y) - (fp / length(y)) * (pt / (1 - pt))
}
for (pt in DCA_PTS) {
  out[sprintf("dca_nb_m1_%.2f", pt)] <- nb(y, p, pt)
  out[sprintf("dca_nb_all_%.2f", pt)] <- nb(y, rep(1, length(y)), pt)
}

rec <- read.csv(REC_PATH)
yr <- rec$y
old <- rec$p_old
new <- rec$p_new

nri_components <- function(y, up, down) {
  z1 <- up[y == 1] - down[y == 1]
  z0 <- down[y == 0] - up[y == 0]
  c(plus = mean(z1), minus = mean(z0),
    se = sqrt(var(z1) / sum(y) + var(z0) / sum(1 - y)))
}
cont <- nri_components(yr, as.numeric(new > old), as.numeric(new < old))
out["nri_plus"] <- cont[["plus"]]
out["nri_minus"] <- cont[["minus"]]
out["nri_continuous"] <- cont[["plus"]] + cont[["minus"]]
out["nri_continuous_se"] <- cont[["se"]]

cutpoints <- c(0, CAT_CUTOFFS, 1)
cat_old <- as.integer(cut(old, cutpoints, include.lowest = TRUE))
cat_new <- as.integer(cut(new, cutpoints, include.lowest = TRUE))
cati <- nri_components(yr, as.numeric(cat_new > cat_old), as.numeric(cat_new < cat_old))
out["nri_cat_plus"] <- cati[["plus"]]
out["nri_cat_minus"] <- cati[["minus"]]
out["nri_categorical"] <- cati[["plus"]] + cati[["minus"]]
out["nri_categorical_se"] <- cati[["se"]]

delta <- new - old
out["idi"] <- mean(delta[yr == 1]) - mean(delta[yr == 0])
out["idi_se"] <- sqrt(var(delta[yr == 1]) / sum(yr) + var(delta[yr == 0]) / sum(1 - yr))

d_old <- rank_parts(yr, old)
d_new <- rank_parts(yr, new)
cov_components <- cov(d_old$s10, d_new$s10) / d_old$n1 +
  cov(d_old$s01, d_new$s01) / d_old$n0
var_diff <- d_old$se^2 + d_new$se^2 - 2 * cov_components
out["dauc"] <- d_new$auc - d_old$auc
out["dauc_se"] <- sqrt(max(var_diff, 0))
out["auc_old"] <- d_old$auc
out["auc_new"] <- d_new$auc

if (requireNamespace("rms", quietly = TRUE)) {
  vp <- suppressWarnings(rms::val.prob(p, y, pl = FALSE))
  out["rms_brier"] <- unname(vp["Brier"])
  out["rms_intercept"] <- unname(vp["Intercept"])
  out["rms_slope"] <- unname(vp["Slope"])
  out["rms_spiegelhalter_z"] <- unname(vp["S:z"])
}

if (requireNamespace("dcurves", quietly = TRUE)) {
  dd <- data.frame(.outcome = y, .p = p)
  dc <- suppressMessages(dcurves::dca(.outcome ~ .p, data = dd, thresholds = DCA_PTS_VEC))
  tab <- dc$dca
  for (pt in DCA_PTS) {
    sel <- tab$variable == ".p" & abs(tab$threshold - pt) < 1e-8
    if (any(sel)) out[sprintf("dcurves_nb_%.2f", pt)] <- tab$net_benefit[sel][1]
  }
}

for (name in names(out)) {
  cat(sprintf("%s,%.17g\n", name, out[[name]]))
}
"""


def _run_r(fixtures: dict[str, Path], directory: Path) -> tuple[dict[str, float], str]:
    rscript = shutil.which("Rscript")
    if not rscript:
        raise RuntimeError("Rscript not found on PATH")
    script = R_TEMPLATE
    script = script.replace("CAL_PATH", json.dumps(str(fixtures["calibration"])))
    script = script.replace("REC_PATH", json.dumps(str(fixtures["reclassification"])))
    script = script.replace("GROUPS", str(FIXTURE_GROUPS))
    dca_vector = "c(" + ", ".join(str(v) for v in DCA_THRESHOLDS) + ")"
    script = script.replace("DCA_PTS_VEC", dca_vector)
    script = script.replace("DCA_PTS", dca_vector)
    script = script.replace("CAT_CUTOFFS", "c(0.1, 0.2)")
    script_path = directory / "crosscheck.R"
    script_path.write_text(script, encoding="utf-8")
    completed = subprocess.run(
        [rscript, "--vanilla", str(script_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Rscript failed:\n{completed.stderr.strip()}")
    values: dict[str, float] = {}
    for line in completed.stdout.splitlines():
        if "," not in line:
            continue
        name, raw = line.rsplit(",", 1)
        try:
            values[name.strip()] = float(raw)
        except ValueError:
            continue
    version = subprocess.run(
        [rscript, "-e", "cat(R.version.string)"],
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    return values, version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--write-doc", action="store_true")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="predcal-rcheck-") as tmp:
        directory = Path(tmp)
        fixtures = _fixtures(directory)
        python_values = _python_metrics(fixtures)
        try:
            r_values, r_version = _run_r(fixtures, directory)
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"R cross-check unavailable: {exc}", file=sys.stderr)
            return 2

    shared = sorted(set(python_values) & set(r_values))
    missing = sorted(set(python_values) - set(r_values))
    rows = []
    max_delta = 0.0
    worst = ""
    for name in shared:
        delta = abs(python_values[name] - r_values[name])
        rows.append((name, python_values[name], r_values[name], delta))
        if delta > max_delta:
            max_delta = delta
            worst = name
    optional = {
        "rms_brier": "brier",
        "rms_intercept": "weak_intercept",
        "rms_slope": "weak_slope",
        "rms_spiegelhalter_z": "spiegelhalter_z",
    }
    for threshold in DCA_THRESHOLDS:
        optional[f"dcurves_nb_{threshold:.2f}"] = f"dca_nb_m1_{threshold:.2f}"
    for r_name, py_name in optional.items():
        if r_name in r_values:
            delta = abs(python_values[py_name] - r_values[r_name])
            rows.append((r_name, python_values[py_name], r_values[r_name], delta))
            if delta > max_delta:
                max_delta = delta
                worst = r_name

    if "auc_proc" in r_values:
        delta = abs(python_values["auc"] - r_values["auc_proc"])
        rows.append(("auc_vs_pROC", python_values["auc"], r_values["auc_proc"], delta))
        if delta > max_delta:
            max_delta = delta
            worst = "auc_vs_pROC"

    print(f"R version: {r_version}")
    print(f"Metrics compared: {len(rows)}")
    print(f"{'metric':<24}{'Python':>18}{'R':>20}{'abs delta':>14}")
    for name, py, rv, delta in rows:
        print(f"{name:<24}{py:>18.12f}{rv:>20.12f}{delta:>14.2e}")
    print(f"\nMaximum absolute delta: {max_delta:.3e} ({worst})")

    failed = bool(missing) or max_delta > args.tolerance
    if missing:
        print("Missing R metrics: " + ", ".join(missing), file=sys.stderr)
    if args.write_doc:
        doc = ROOT / "docs" / "r-crosscheck.md"
        lines = [
            "# R cross-verification",
            "",
            f"- R: {r_version}",
            f"- Metrics compared: {len(rows)}",
            f"- Maximum absolute delta: `{max_delta:.3e}` ({worst})",
            f"- Tolerance: `{args.tolerance:.0e}`",
            "",
            "| Metric | Python | R | Abs delta |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, py, rv, delta in rows:
            lines.append(f"| `{name}` | {py:.12f} | {rv:.12f} | {delta:.2e} |")
        doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {doc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
