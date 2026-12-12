import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from clinical_predcal_cli.rcode import (
    calibration_r_code,
    dca_r_code,
    reclassification_r_code,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "r_crosscheck.py"
DOC = ROOT / "docs" / "r-crosscheck.md"


class RCodeGenerationTests(unittest.TestCase):
    def test_calibration_code(self):
        code = calibration_r_code("data.csv", "p_old", "y", 10)
        self.assertIn("library(rms)", code)
        self.assertIn('d[["p_old"]]', code)
        self.assertIn("qlogis(p)", code)
        self.assertIn("val.prob(p, y", code)

    def test_calibration_groups(self):
        code = calibration_r_code("data.csv", "p", "y", 5)
        self.assertIn("length.out = 6", code)

    def test_dca_code(self):
        code = dca_r_code("data.csv", "y", ["m1", "m2"], [0.01, 0.99], 0.01)
        self.assertIn("library(dcurves)", code)
        self.assertIn('`m1` + `m2`', code)
        self.assertIn("seq(0.01, 0.99, by = 0.01)", code)

    def test_dca_explicit_thresholds(self):
        code = dca_r_code("data.csv", "y", ["m1"], [0.1, 0.3], None)
        self.assertIn("thresholds = c(0.1, 0.3)", code)

    def test_reclassification_code(self):
        code = reclassification_r_code("data.csv", "y", "p_old", "p_new", [0.1, 0.2])
        self.assertIn("library(PredictABEL)", code)
        self.assertIn("c(0, 0.1, 0.2, 1)", code)
        self.assertIn("roc.test", code)

    def test_reclassification_continuous_cutoff(self):
        code = reclassification_r_code("data.csv", "y", "p_old", "p_new", None)
        self.assertIn("continuous NRI", code)

    def test_path_is_quoted(self):
        code = calibration_r_code('weird "path".csv', "p", "y", 10)
        self.assertIn('weird \\"path\\".csv', code)


@unittest.skipUnless(shutil.which("Rscript"), "Rscript is required for R cross-verification")
class RCrossCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--tolerance", "1e-10"],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(ROOT),
        )

    def test_exit_status(self):
        self.assertEqual(
            self.completed.returncode,
            0,
            self.completed.stdout + "\n" + self.completed.stderr,
        )

    def test_reports_r_version(self):
        self.assertRegex(self.completed.stdout, r"R version: R version 4\.\d+\.\d+")

    def test_enough_metrics(self):
        match = re.search(r"Metrics compared: (\d+)", self.completed.stdout)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(int(match.group(1)), 30)

    def test_max_delta_below_tolerance(self):
        match = re.search(r"Maximum absolute delta: ([0-9.eE+-]+)", self.completed.stdout)
        self.assertIsNotNone(match)
        delta = float(match.group(1))
        self.assertLess(delta, 1e-10, self.completed.stdout)

    def test_every_metric_within_tolerance(self):
        for line in self.completed.stdout.splitlines():
            parts = line.split()
            if len(parts) != 4:
                continue
            try:
                delta = float(parts[-1])
            except ValueError:
                continue
            self.assertLess(delta, 1e-10, line)

    def test_documentation_matches(self):
        if not DOC.exists():
            self.skipTest("docs/r-crosscheck.md has not been generated")
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("R cross-verification", text)
        self.assertIn("Maximum absolute delta", text)


if __name__ == "__main__":
    unittest.main()
