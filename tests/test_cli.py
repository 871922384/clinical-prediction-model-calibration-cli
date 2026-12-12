import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from clinical_predcal_cli.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "predcal_synthetic.csv"


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


class HelpAndVersionTests(unittest.TestCase):
    def test_no_arguments_prints_help(self):
        code, out, _ = run_cli([])
        self.assertEqual(code, 0)
        self.assertIn("calibration", out)

    def test_help_flag(self):
        code, out, _ = run_cli(["--help"])
        self.assertEqual(code, 0)
        for command in ("calibration", "dca", "reclassification", "tripod-checklist"):
            self.assertIn(command, out)

    def test_version(self):
        code, out, _ = run_cli(["--version"])
        self.assertEqual(code, 0)
        self.assertRegex(out.strip(), r"^clinical-predcal \d+\.\d+\.\d+$")

    def test_unknown_command(self):
        code, _, err = run_cli(["nope"])
        self.assertEqual(code, 2)
        self.assertTrue(err)


class CalibrationCliTests(unittest.TestCase):
    def test_text_output(self):
        code, out, _ = run_cli(
            ["calibration", str(EXAMPLE), "--p-col", "p_old"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Calibration analysis", out)
        self.assertIn("AUC (DeLong)", out)
        self.assertIn("Hosmer-Lemeshow", out)

    def test_json_schema(self):
        code, out, _ = run_cli(
            ["calibration", str(EXAMPLE), "--p-col", "p_old", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["tool"], "clinical-predcal")
        self.assertEqual(payload["command"], "calibration")
        for key in ("citl", "weak_calibration", "oe_ratio", "brier", "auc"):
            self.assertIn(key, payload["results"])

    def test_json_is_quantized(self):
        _, out, _ = run_cli(["calibration", str(EXAMPLE), "--p-col", "p_old", "--json"])
        payload = json.loads(out)
        text = json.dumps(payload)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_out_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "cal.json"
            code, out, _ = run_cli(
                ["calibration", str(EXAMPLE), "--p-col", "p_old", "--json", "--out", str(target)]
            )
            self.assertEqual(code, 0)
            self.assertEqual(out, "")
            self.assertIn("results", json.loads(target.read_text(encoding="utf-8")))

    def test_groups_option(self):
        _, out, _ = run_cli(
            ["calibration", str(EXAMPLE), "--p-col", "p_old", "--groups", "5", "--json"]
        )
        payload = json.loads(out)
        self.assertEqual(len(payload["results"]["bins"]), 5)
        self.assertEqual(payload["results"]["hosmer_lemeshow"]["df"], 3)

    def test_r_code(self):
        code, out, _ = run_cli(["calibration", str(EXAMPLE), "--p-col", "p_old", "--r-code"])
        self.assertEqual(code, 0)
        self.assertIn("library(rms)", out)
        self.assertIn("glm(y ~ 1", out)

    def test_r_code_parses(self):
        if not shutil.which("Rscript"):
            self.skipTest("Rscript not available")
        _, out, _ = run_cli(["calibration", str(EXAMPLE), "--p-col", "p_old", "--r-code"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "code.R"
            path.write_text(out, encoding="utf-8")
            completed = subprocess.run(
                ["Rscript", "-e", f'parse(file="{path}")'],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_json_and_r_code_conflict(self):
        code, _, err = run_cli(
            ["calibration", str(EXAMPLE), "--p-col", "p_old", "--json", "--r-code"]
        )
        self.assertEqual(code, 2)
        self.assertIn("mutually exclusive", err)

    def test_missing_input(self):
        code, _, err = run_cli(["calibration", "/no/such/file.csv"])
        self.assertEqual(code, 2)
        self.assertIn("error", err)

    def test_missing_column(self):
        code, _, err = run_cli(
            ["calibration", str(EXAMPLE), "--p-col", "absent"]
        )
        self.assertEqual(code, 2)
        self.assertIn("absent", err)


class DcaCliTests(unittest.TestCase):
    def test_auto_detect_models(self):
        code, out, _ = run_cli(["dca", str(EXAMPLE), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(set(payload["results"]["models"]), {"p_old", "p_new", "p_true"})

    def test_explicit_models(self):
        _, out, _ = run_cli(["dca", str(EXAMPLE), "--models", "p_old", "--json"])
        payload = json.loads(out)
        self.assertEqual(list(payload["results"]["models"]), ["p_old"])
        self.assertEqual(payload["input"]["models"], ["p_old"])

    def test_custom_thresholds(self):
        _, out, _ = run_cli(
            ["dca", str(EXAMPLE), "--models", "p_new", "--thresholds", "0.1,0.3,0.5", "--json"]
        )
        payload = json.loads(out)
        self.assertEqual(payload["results"]["thresholds"], [0.1, 0.3, 0.5])

    def test_text_output(self):
        code, out, _ = run_cli(["dca", str(EXAMPLE), "--models", "p_old"])
        self.assertEqual(code, 0)
        self.assertIn("Decision curve analysis", out)
        self.assertIn("Net benefit", out)

    def test_nia_present(self):
        _, out, _ = run_cli(
            ["dca", str(EXAMPLE), "--models", "p_new", "--thresholds", "0.3", "--json"]
        )
        payload = json.loads(out)
        row = payload["results"]["models"]["p_new"][0]
        self.assertIn("net_interventions_avoided", row)
        self.assertGreater(row["net_interventions_avoided"], 0.0)

    def test_r_code(self):
        code, out, _ = run_cli(["dca", str(EXAMPLE), "--models", "p_old,p_new", "--r-code"])
        self.assertEqual(code, 0)
        self.assertIn("library(dcurves)", out)
        self.assertIn("dca(.outcome ~", out)

    def test_threshold_validation(self):
        code, _, err = run_cli(
            ["dca", str(EXAMPLE), "--min-pt", "0.9", "--max-pt", "0.1"]
        )
        self.assertEqual(code, 2)
        self.assertIn("error", err)


class ReclassificationCliTests(unittest.TestCase):
    def test_text_output(self):
        code, out, _ = run_cli(
            ["reclassification", str(EXAMPLE), "--old", "p_old", "--new", "p_new"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Continuous (category-free) NRI", out)
        self.assertIn("Delta AUC", out)

    def test_json_with_cutoffs(self):
        _, out, _ = run_cli(
            [
                "reclassification",
                str(EXAMPLE),
                "--old",
                "p_old",
                "--new",
                "p_new",
                "--cutoffs",
                "0.1,0.2",
                "--json",
            ]
        )
        payload = json.loads(out)
        self.assertIsNotNone(payload["results"]["categorical_nri"])
        self.assertEqual(payload["results"]["categorical_nri"]["cutoffs"], [0.1, 0.2])

    def test_json_without_cutoffs(self):
        _, out, _ = run_cli(
            ["reclassification", str(EXAMPLE), "--old", "p_old", "--new", "p_new", "--json"]
        )
        payload = json.loads(out)
        self.assertIsNone(payload["results"]["categorical_nri"])

    def test_r_code(self):
        code, out, _ = run_cli(
            ["reclassification", str(EXAMPLE), "--cutoffs", "0.1", "--r-code"]
        )
        self.assertEqual(code, 0)
        self.assertIn("library(PredictABEL)", out)

    def test_bad_cutoff(self):
        code, _, err = run_cli(
            ["reclassification", str(EXAMPLE), "--cutoffs", "1.5"]
        )
        self.assertEqual(code, 2)
        self.assertIn("outside", err)


class PlotCliTests(unittest.TestCase):
    def test_calibration_svg(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "cal.svg"
            code, out, _ = run_cli(
                ["plot-calibration", str(EXAMPLE), "--p-col", "p_old", "--out", str(target)]
            )
            self.assertEqual(code, 0)
            root = ET.parse(target).getroot()
            self.assertTrue(root.tag.endswith("svg"))
            self.assertGreater(len(root.findall(".//{http://www.w3.org/2000/svg}circle")), 5)

    def test_dca_svg(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "dca.svg"
            code, _, _ = run_cli(
                ["plot-dca", str(EXAMPLE), "--models", "p_old,p_new", "--out", str(target)]
            )
            self.assertEqual(code, 0)
            root = ET.parse(target).getroot()
            self.assertTrue(root.tag.endswith("svg"))
            self.assertGreater(len(root.findall(".//{http://www.w3.org/2000/svg}path")), 2)

    def test_plot_r_code(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "code.R"
            code, _, _ = run_cli(
                ["plot-calibration", str(EXAMPLE), "--p-col", "p_old", "--r-code", "--out", str(target)]
            )
            self.assertEqual(code, 0)
            self.assertIn("val.prob", target.read_text(encoding="utf-8"))


class TripodCliTests(unittest.TestCase):
    def test_markdown_default(self):
        code, out, _ = run_cli(["tripod-checklist"])
        self.assertEqual(code, 0)
        self.assertIn("TRIPOD+AI", out)
        self.assertIn("27 of 27", out)

    def test_json_alias(self):
        _, out, _ = run_cli(["tripod-checklist", "--json"])
        payload = json.loads(out)
        self.assertEqual(payload["items_count"], 27)
        self.assertEqual(len(payload["items"]), 27)

    def test_section_filter(self):
        _, out, _ = run_cli(["tripod-checklist", "--section", "methods", "--json"])
        payload = json.loads(out)
        self.assertTrue(all(item["section"] == "methods" for item in payload["items"]))
        self.assertLess(payload["items_count"], 27)

    def test_study_type_development(self):
        _, out, _ = run_cli(["tripod-checklist", "--study-type", "development", "--json"])
        payload = json.loads(out)
        self.assertNotIn(
            "External validation",
            [item["topic"] for item in payload["items"]],
        )

    def test_study_type_validation(self):
        _, out, _ = run_cli(["tripod-checklist", "--study-type", "validation", "--json"])
        payload = json.loads(out)
        self.assertNotIn(
            "Model development",
            [item["topic"] for item in payload["items"]],
        )

    def test_invalid_section(self):
        code, _, err = run_cli(["tripod-checklist", "--section", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("unknown section", err)


class EnginesTests(unittest.TestCase):
    def test_text(self):
        code, out, _ = run_cli(["engines"])
        self.assertEqual(code, 0)
        self.assertIn("calibration-in-the-large", out)
        self.assertIn("net benefit", out)

    def test_json(self):
        _, out, _ = run_cli(["engines", "--json"])
        payload = json.loads(out)
        self.assertIn("calibration", payload["engines"])
        self.assertIn("reclassification", payload["engines"])


if __name__ == "__main__":
    unittest.main()
