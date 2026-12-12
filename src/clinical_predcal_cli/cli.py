"""Command-line interface for clinical-predcal."""

from __future__ import annotations

import argparse
import json
import math
import sys

from . import __version__
from .calibration import calibrate
from .dca import DEFAULT_MAX_PT, DEFAULT_MIN_PT, DEFAULT_STEP, dca, parse_thresholds, threshold_grid
from .io import DataError, Table, load_table, write_text
from .rcode import calibration_r_code, dca_r_code, reclassification_r_code
from .reclassification import reclassification
from .svg import calibration_svg, dca_svg
from .tripod import SECTION_ORDER, checklist, checklist_markdown

ENGINES = {
    "calibration": [
        "calibration-in-the-large (logistic intercept, slope fixed at 1)",
        "weak calibration (Cox logistic intercept and slope)",
        "observed/expected ratio with log-scale CI",
        "Brier score, scaled Brier score",
        "Spiegelhalter z-test",
        "ICI, E50, E90, Emax (quantile-grouped curve with linear interpolation)",
        "Hosmer-Lemeshow C statistic",
        "AUC with DeLong (1988) SE and 95% CI",
    ],
    "dca": [
        "net benefit across threshold probabilities",
        "net interventions avoided per 100 patients",
        "treat-all and treat-none reference strategies",
        "threshold range where a model beats both references",
    ],
    "reclassification": [
        "continuous (category-free) NRI with asymptotic SE",
        "categorical NRI with reclassification tables",
        "IDI (integrated discrimination improvement)",
        "delta AUC with paired DeLong test",
    ],
    "plot-calibration": [
        "SVG calibration plot with grouped estimates and Wilson intervals",
        "ideal line, logistic calibration curve, predicted-probability histogram",
    ],
    "plot-dca": [
        "SVG decision curve plot with treat-all, treat-none and model curves",
    ],
    "tripod-checklist": [
        "TRIPOD+AI (2024) 27-item reporting scaffold",
    ],
}


def _jsonable(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(f"{value:.12g}")
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _dumps(payload: dict) -> str:
    return json.dumps(_jsonable(payload), indent=2, sort_keys=False, allow_nan=False) + "\n"


def _f(value, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, str):
        return value
    if not math.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def _p_label(value) -> str:
    if value is None or not math.isfinite(value):
        return "p = NA"
    if value < 0.001:
        return "p < 0.001"
    return f"p = {value:.4f}"


def _ci(low, high, digits: int = 4) -> str:
    if low is None or high is None:
        return "NA"
    return f"{low:.{digits}f} to {high:.{digits}f}"


def _numeric_columns(table: Table, exclude: set[str]) -> list[str]:
    names = []
    for name in table.names:
        if name in exclude:
            continue
        values = [v for v in table.columns[name] if v not in (None, "")]
        if not values:
            continue
        try:
            for value in values:
                float(value)
        except (TypeError, ValueError):
            continue
        names.append(name)
    return names


def _calibration_input(args) -> tuple[list[float], list[float], dict]:
    table = load_table(args.input)
    p = table.numeric(args.p_col)
    y = table.binary(args.y_col)
    meta = {
        "path": args.input,
        "p_col": table.resolve(args.p_col),
        "y_col": table.resolve(args.y_col),
        "n": len(y),
    }
    return p, y, meta


def _dca_input(args) -> tuple[list[float], dict[str, list[float]], dict]:
    table = load_table(args.input)
    y = table.binary(args.y_col)
    excluded = {table.resolve(args.y_col)}
    if args.models:
        requested = [chunk.strip() for chunk in args.models.split(",") if chunk.strip()]
        if not requested:
            raise DataError("--models did not contain any column names")
        names = [table.resolve(name) for name in requested]
    else:
        names = _numeric_columns(table, excluded)
        if not names:
            raise DataError(
                "no numeric model probability columns detected; pass --models m1,m2"
            )
    models = {name: table.numeric(name) for name in names}
    meta = {
        "path": args.input,
        "y_col": table.resolve(args.y_col),
        "models": names,
        "n": len(y),
    }
    return y, models, meta


def _reclass_input(args) -> tuple[list[float], list[float], list[float], dict]:
    table = load_table(args.input)
    y = table.binary(args.y_col)
    old = table.numeric(args.old)
    new = table.numeric(args.new)
    meta = {
        "path": args.input,
        "y_col": table.resolve(args.y_col),
        "old_col": table.resolve(args.old),
        "new_col": table.resolve(args.new),
        "n": len(y),
    }
    return y, old, new, meta


def _thresholds(args) -> tuple[list[float], dict]:
    if args.thresholds:
        values = parse_thresholds(args.thresholds)
        return values, {
            "source": "explicit",
            "min_pt": min(values),
            "max_pt": max(values),
            "count": len(values),
        }
    values = threshold_grid(args.min_pt, args.max_pt, args.step)
    return values, {
        "source": "grid",
        "min_pt": args.min_pt,
        "max_pt": args.max_pt,
        "step": args.step,
        "count": len(values),
    }


def _emit(args, payload: dict, text: str) -> None:
    if args.json:
        content = _dumps(payload)
    else:
        content = text
    write_text(args.out, content)


# ---------------------------------------------------------------------------
# Text renderers
# ---------------------------------------------------------------------------


def _calibration_text(result: dict, meta: dict) -> str:
    weak = result["weak_calibration"]
    lines = [
        "Calibration analysis",
        "====================",
        f"Input               {meta['path']}",
        f"Records             {result['n']} ({result['events']} events, "
        f"{result['non_events']} non-events)",
        f"Prevalence          {_f(result['prevalence'])}",
        f"Confidence level    {result['ci_level']:.0%}",
        "",
        "Discrimination",
        f"  AUC (DeLong)      {_f(result['auc']['auc'])} "
        f"(95% CI {_ci(result['auc']['ci_low'], result['auc']['ci_high'])}; "
        f"SE {_f(result['auc']['se'])})",
        "",
        "Calibration",
        f"  CITL (intercept)  {_f(result['citl']['intercept'])} "
        f"(95% CI {_ci(result['citl']['ci_low'], result['citl']['ci_high'])}; "
        f"{_p_label(result['citl']['p_value'])})",
        f"  Calibration slope {_f(weak['slope'])} "
        f"(95% CI {_ci(weak['ci_slope_low'], weak['ci_slope_high'])})",
        f"  Slope = 1 test    z = {_f(weak['slope_z'])}, "
        f"{_p_label(weak['slope_p_value'])}",
        f"  O/E ratio         {_f(result['oe_ratio']['ratio'])} "
        f"(95% CI {_ci(result['oe_ratio']['ci_low'], result['oe_ratio']['ci_high'])})",
        "",
        "Overall fit",
        f"  Brier score       {_f(result['brier']['brier'])} "
        f"(scaled {_f(result['brier']['scaled_brier'])})",
        f"  Spiegelhalter z   {_f(result['spiegelhalter']['z'])}, "
        f"{_p_label(result['spiegelhalter']['p_value'])}",
        f"  Hosmer-Lemeshow   chi2 = {_f(result['hosmer_lemeshow']['chi2'])}, "
        f"df = {result['hosmer_lemeshow']['df']}, "
        f"{_p_label(result['hosmer_lemeshow']['p_value'])}",
        "",
        "Calibration error (quantile-grouped curve, linear interpolation)",
        f"  ICI {_f(result['calibration_error']['ici'])}   "
        f"E50 {_f(result['calibration_error']['e50'])}   "
        f"E90 {_f(result['calibration_error']['e90'])}   "
        f"Emax {_f(result['calibration_error']['emax'])}",
        "",
        f"Calibration groups ({len(result['bins'])})",
        "  bin      n   predicted   observed   95% CI (Wilson)",
    ]
    for entry in result["bins"]:
        lines.append(
            f"  {entry['index']:>3} {entry['n']:>6}   {_f(entry['mean_predicted'])}"
            f"     {_f(entry['observed_rate'])}    "
            f"{_ci(entry['wilson_low'], entry['wilson_high'])}"
        )
    if result["warnings"]:
        lines.append("")
        lines.append("Warnings")
        for warning in result["warnings"]:
            lines.append(f"  - {warning}")
    return "\n".join(lines) + "\n"


def _dca_text(result: dict, meta: dict) -> str:
    lines = [
        "Decision curve analysis",
        "=======================",
        f"Input               {meta['path']}",
        f"Records             {result['n']} ({result['events']} events, "
        f"{result['non_events']} non-events)",
        f"Prevalence          {_f(result['prevalence'])}",
        f"Thresholds          {len(result['thresholds'])} values from "
        f"{result['thresholds'][0]:g} to {result['thresholds'][-1]:g}",
        f"Treatment rule      {result['threshold_rule']}",
        "",
    ]
    for name in meta["models"]:
        summary = result["summary"][name]
        ranges = ", ".join(
            f"{low:g}" if low == high else f"{low:g}-{high:g}"
            for low, high in summary["ranges"]
        ) or "none"
        lines.extend(
            [
                f"Model {name}",
                f"  Maximum net benefit   {_f(summary['max_net_benefit'])} "
                f"at threshold {summary['max_net_benefit_threshold']:g}",
                f"  Beats treat-all and treat-none at "
                f"{summary['n_thresholds_above_both']} thresholds ({ranges})",
                "",
            ]
        )
    lines.append("Net benefit at selected thresholds")
    lines.append("  threshold    treat all" + "".join(f"   {name:>10}" for name in meta["models"]))
    all_rows = result["treat_all"]
    step = max(1, len(all_rows) // 10)
    for index in list(range(0, len(all_rows), step)) + [len(all_rows) - 1]:
        row = all_rows[index]
        pt = row["threshold"]
        cells = "".join(
            f"   {_f(result['models'][name][index]['net_benefit']):>10}"
            for name in meta["models"]
        )
        lines.append(f"  {pt:>9.3f}    {_f(row['net_benefit']):>10}{cells}")
    return "\n".join(lines) + "\n"


def _reclassification_text(result: dict, meta: dict) -> str:
    cont = result["continuous_nri"]
    idi_result = result["idi"]
    dauc = result["dauc"]
    lines = [
        "Reclassification analysis",
        "=========================",
        f"Input               {meta['path']}",
        f"Records             {result['n']} ({result['events']} events, "
        f"{result['non_events']} non-events)",
        f"Confidence level    {result['ci_level']:.0%}",
        "",
        "Continuous (category-free) NRI",
        f"  NRI+ (events)     {_f(cont['nri_plus'])} "
        f"(up {cont['up_events']}, down {cont['down_events']})",
        f"  NRI- (non-events) {_f(cont['nri_minus'])} "
        f"(up {cont['up_non_events']}, down {cont['down_non_events']})",
        f"  NRI               {_f(cont['nri'])} "
        f"(95% CI {_ci(cont['ci_low'], cont['ci_high'])}; "
        f"z = {_f(cont['z'])}, {_p_label(cont['p_value'])})",
        "",
        "IDI",
        f"  Discrimination slope  old {_f(idi_result['slope_old'])} -> "
        f"new {_f(idi_result['slope_new'])}",
        f"  IDI               {_f(idi_result['idi'])} "
        f"(95% CI {_ci(idi_result['ci_low'], idi_result['ci_high'])}; "
        f"z = {_f(idi_result['z'])}, {_p_label(idi_result['p_value'])})",
        f"  Relative IDI      {_f(idi_result['relative_idi'])}",
        "",
        "Delta AUC (paired DeLong)",
        f"  AUC old {_f(dauc['auc_a'])} -> new {_f(dauc['auc_b'])}; "
        f"delta {_f(dauc['delta'])}",
        f"  95% CI {_ci(dauc['ci_low'], dauc['ci_high'])}; "
        f"z = {_f(dauc['z'])}, {_p_label(dauc['p_value'])}",
    ]
    cat = result["categorical_nri"]
    if cat:
        lines.extend(
            [
                "",
                f"Categorical NRI (cutoffs {', '.join(f'{c:g}' for c in cat['cutoffs'])})",
                f"  NRI+ {_f(cat['nri_plus'])}   NRI- {_f(cat['nri_minus'])}   "
                f"NRI {_f(cat['nri'])} "
                f"(95% CI {_ci(cat['ci_low'], cat['ci_high'])}; "
                f"{_p_label(cat['p_value'])})",
                "",
                "  Reclassification table, events (rows = old, columns = new)",
                "  " + " " * 18 + "".join(f"{label:>16}" for label in cat["categories"]),
            ]
        )
        for label, row in zip(cat["categories"], cat["tables"]["events"]["counts"]):
            lines.append(f"  {label:>16}  " + "".join(f"{value:>16}" for value in row))
        lines.append("")
        lines.append("  Reclassification table, non-events (rows = old, columns = new)")
        lines.append("  " + " " * 18 + "".join(f"{label:>16}" for label in cat["categories"]))
        for label, row in zip(cat["categories"], cat["tables"]["non_events"]["counts"]):
            lines.append(f"  {label:>16}  " + "".join(f"{value:>16}" for value in row))
    if result["warnings"]:
        lines.append("")
        lines.append("Warnings")
        for warning in result["warnings"]:
            lines.append(f"  - {warning}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-predcal",
        description=(
            "Validation, calibration and decision curve analysis for clinical "
            "prediction models. Statistical tooling only; not for patient-care decisions."
        ),
        epilog="Documentation: https://jikeyan.cn/en/tools/",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def add_json_out(p, default_out_help="write output to a file instead of stdout"):
        p.add_argument("--json", action="store_true", help="emit a JSON document")
        p.add_argument("--out", default=None, metavar="FILE", help=default_out_help)

    cal = sub.add_parser(
        "calibration",
        help="calibration-in-the-large, slope, O/E, Brier, ICI, HL and AUC",
    )
    cal.add_argument("input", help="CSV or JSON dataset, or - for stdin")
    cal.add_argument("--p-col", default="p", help="predicted probability column (default: p)")
    cal.add_argument("--y-col", default="y", help="binary outcome column (default: y)")
    cal.add_argument("--groups", type=int, default=10, help="quantile groups (default: 10)")
    cal.add_argument("--r-code", action="store_true", help="print reproducible R code")
    add_json_out(cal)

    dca_p = sub.add_parser("dca", help="decision curve analysis")
    dca_p.add_argument("input", help="CSV or JSON dataset, or - for stdin")
    dca_p.add_argument("--y-col", default="y")
    dca_p.add_argument("--models", default=None, help="comma-separated probability columns")
    dca_p.add_argument("--min-pt", type=float, default=DEFAULT_MIN_PT)
    dca_p.add_argument("--max-pt", type=float, default=DEFAULT_MAX_PT)
    dca_p.add_argument("--step", type=float, default=DEFAULT_STEP)
    dca_p.add_argument("--thresholds", default=None, help="explicit comma-separated thresholds")
    dca_p.add_argument("--r-code", action="store_true", help="print reproducible R code")
    add_json_out(dca_p)

    rec = sub.add_parser("reclassification", help="continuous and categorical NRI, IDI, dAUC")
    rec.add_argument("input", help="CSV or JSON dataset, or - for stdin")
    rec.add_argument("--y-col", default="y")
    rec.add_argument("--old", default="p_old", help="baseline probability column (default: p_old)")
    rec.add_argument("--new", default="p_new", help="updated probability column (default: p_new)")
    rec.add_argument("--cutoffs", default=None, help="comma-separated risk cutoffs, e.g. 0.1,0.2")
    rec.add_argument("--r-code", action="store_true", help="print reproducible R code")
    add_json_out(rec)

    pcal = sub.add_parser("plot-calibration", help="write a publication-ready SVG calibration plot")
    pcal.add_argument("input", help="CSV or JSON dataset, or - for stdin")
    pcal.add_argument("--p-col", default="p")
    pcal.add_argument("--y-col", default="y")
    pcal.add_argument("--groups", type=int, default=10)
    pcal.add_argument("--title", default="Calibration plot")
    pcal.add_argument("--r-code", action="store_true")
    pcal.add_argument("--out", default="calibration.svg", help="output SVG path (default: calibration.svg)")

    pdca = sub.add_parser("plot-dca", help="write a publication-ready SVG decision curve plot")
    pdca.add_argument("input", help="CSV or JSON dataset, or - for stdin")
    pdca.add_argument("--y-col", default="y")
    pdca.add_argument("--models", default=None)
    pdca.add_argument("--min-pt", type=float, default=DEFAULT_MIN_PT)
    pdca.add_argument("--max-pt", type=float, default=DEFAULT_MAX_PT)
    pdca.add_argument("--step", type=float, default=DEFAULT_STEP)
    pdca.add_argument("--thresholds", default=None)
    pdca.add_argument("--y-min", type=float, default=None, help="lower y-axis clamp for net benefit")
    pdca.add_argument("--title", default=None)
    pdca.add_argument("--r-code", action="store_true")
    pdca.add_argument("--out", default="dca.svg", help="output SVG path (default: dca.svg)")

    trip = sub.add_parser("tripod-checklist", help="TRIPOD+AI 27-item reporting scaffold")
    trip.add_argument("--format", choices=("md", "json"), default="md")
    trip.add_argument("--json", action="store_true", help="alias for --format json")
    trip.add_argument(
        "--section",
        default=None,
        help="comma-separated sections: " + ", ".join(SECTION_ORDER),
    )
    trip.add_argument(
        "--study-type",
        choices=("development", "validation", "both"),
        default="both",
    )
    trip.add_argument("--out", default=None)

    eng = sub.add_parser("engines", help="list analytical engines and conventions")
    eng.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "calibration":
            p, y, meta = _calibration_input(args)
            if args.r_code and args.json:
                raise DataError("--r-code and --json are mutually exclusive")
            result = calibrate(p, y, groups=args.groups)
            if args.r_code:
                code = calibration_r_code(args.input, meta["p_col"], meta["y_col"], args.groups)
                write_text(args.out, code)
                return 0
            payload = {
                "tool": "clinical-predcal",
                "version": __version__,
                "command": "calibration",
                "input": meta,
                "results": result,
            }
            _emit(args, payload, _calibration_text(result, meta))
            return 0

        if args.command == "dca":
            y, models, meta = _dca_input(args)
            if args.r_code and args.json:
                raise DataError("--r-code and --json are mutually exclusive")
            thresholds, grid_meta = _thresholds(args)
            result = dca(y, models, thresholds)
            if args.r_code:
                code = dca_r_code(
                    args.input,
                    meta["y_col"],
                    meta["models"],
                    thresholds,
                    None if args.thresholds else args.step,
                )
                write_text(args.out, code)
                return 0
            payload = {
                "tool": "clinical-predcal",
                "version": __version__,
                "command": "dca",
                "input": meta,
                "thresholds": grid_meta,
                "results": result,
            }
            _emit(args, payload, _dca_text(result, meta))
            return 0

        if args.command == "reclassification":
            y, old, new, meta = _reclass_input(args)
            if args.r_code and args.json:
                raise DataError("--r-code and --json are mutually exclusive")
            cutoffs = parse_thresholds(args.cutoffs) if args.cutoffs else None
            result = reclassification(y, old, new, cutoffs=cutoffs)
            if args.r_code:
                code = reclassification_r_code(
                    args.input, meta["y_col"], meta["old_col"], meta["new_col"], cutoffs
                )
                write_text(args.out, code)
                return 0
            payload = {
                "tool": "clinical-predcal",
                "version": __version__,
                "command": "reclassification",
                "input": meta,
                "results": result,
            }
            _emit(args, payload, _reclassification_text(result, meta))
            return 0

        if args.command == "plot-calibration":
            p, y, meta = _calibration_input(args)
            if args.r_code:
                write_text(
                    args.out,
                    calibration_r_code(args.input, meta["p_col"], meta["y_col"], args.groups),
                )
                return 0
            result = calibrate(p, y, groups=args.groups)
            svg = calibration_svg(result, title=args.title, probabilities=p)
            write_text(args.out, svg)
            return 0

        if args.command == "plot-dca":
            y, models, meta = _dca_input(args)
            if args.r_code:
                thresholds, _ = _thresholds(args)
                write_text(
                    args.out,
                    dca_r_code(
                        args.input,
                        meta["y_col"],
                        meta["models"],
                        thresholds,
                        None if args.thresholds else args.step,
                    ),
                )
                return 0
            thresholds, _ = _thresholds(args)
            result = dca(y, models, thresholds)
            svg = dca_svg(result, title=args.title, y_min_override=args.y_min)
            write_text(args.out, svg)
            return 0

        if args.command == "tripod-checklist":
            as_json = args.json or args.format == "json"
            if as_json:
                payload = checklist(args.study_type, args.section)
                write_text(args.out, _dumps(payload))
            else:
                write_text(args.out, checklist_markdown(args.study_type, args.section))
            return 0

        if args.command == "engines":
            if args.json:
                write_text(None, _dumps({"version": __version__, "engines": ENGINES}))
            else:
                lines = [f"clinical-predcal {__version__}", ""]
                for name, entries in ENGINES.items():
                    lines.append(name)
                    for entry in entries:
                        lines.append(f"  - {entry}")
                    lines.append("")
                write_text(None, "\n".join(lines))
            return 0

        parser.error(f"unknown command {args.command!r}")
        return 2
    except (DataError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
