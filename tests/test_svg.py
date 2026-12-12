import csv
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from clinical_predcal_cli.calibration import calibrate
from clinical_predcal_cli.dca import dca, threshold_grid
from clinical_predcal_cli.svg import calibration_svg, dca_svg

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "predcal_synthetic.csv"
NS = "{http://www.w3.org/2000/svg}"


def load_example():
    with EXAMPLE.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [float(row["y"]) for row in rows],
        [float(row["p_old"]) for row in rows],
        [float(row["p_new"]) for row in rows],
    )


class CalibrationSvgTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.old, cls.new = load_example()
        cls.result = calibrate(cls.old, cls.y)
        cls.svg = calibration_svg(cls.result, probabilities=cls.old)

    def test_is_valid_xml(self):
        root = ET.fromstring(self.svg)
        self.assertTrue(root.tag.endswith("svg"))

    def test_dimensions(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.get("width"), "760")
        self.assertEqual(root.get("height"), "580")

    def test_has_title(self):
        self.assertIn("<title>", self.svg)

    def test_has_binned_points(self):
        root = ET.fromstring(self.svg)
        self.assertGreaterEqual(len(root.findall(f".//{NS}circle")), 10)

    def test_has_error_bars(self):
        root = ET.fromstring(self.svg)
        self.assertGreaterEqual(len(root.findall(f".//{NS}line")), 30)

    def test_has_paths(self):
        root = ET.fromstring(self.svg)
        self.assertGreaterEqual(len(root.findall(f".//{NS}path")), 1)

    def test_stats_box_text(self):
        self.assertIn("AUC", self.svg)
        self.assertIn("Calibration slope", self.svg)
        self.assertIn("Brier", self.svg)

    def test_axis_labels(self):
        self.assertIn("Predicted probability", self.svg)
        self.assertIn("Observed proportion", self.svg)

    def test_deterministic(self):
        again = calibration_svg(self.result, probabilities=self.old)
        self.assertEqual(self.svg, again)

    def test_no_invalid_numbers(self):
        self.assertNotIn("nan", self.svg.lower())
        self.assertNotIn("None", self.svg)

    def test_title_is_escaped(self):
        svg = calibration_svg(self.result, title="A & B <test>", probabilities=self.old)
        ET.fromstring(svg)
        self.assertIn("A &amp; B &lt;test&gt;", svg)

    def test_different_probabilities_change_histogram(self):
        other = calibration_svg(self.result, probabilities=[0.9] * len(self.old))
        self.assertNotEqual(self.svg, other)

    def test_without_probabilities(self):
        svg = calibration_svg(self.result)
        ET.fromstring(svg)


class DcaSvgTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.old, cls.new = load_example()
        cls.result = dca(
            cls.y,
            {"p_old": cls.old, "p_new": cls.new},
            threshold_grid(0.01, 0.99, 0.01),
        )
        cls.svg = dca_svg(cls.result)

    def test_is_valid_xml(self):
        ET.fromstring(self.svg)

    def test_dimensions(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.get("width"), "760")
        self.assertEqual(root.get("height"), "540")

    def test_three_curves(self):
        root = ET.fromstring(self.svg)
        self.assertGreaterEqual(len(root.findall(f".//{NS}path")), 4)

    def test_legend_labels(self):
        self.assertIn("Treat all", self.svg)
        self.assertIn("Treat none", self.svg)
        self.assertIn("p_old", self.svg)

    def test_axis_labels(self):
        self.assertIn("Threshold probability", self.svg)
        self.assertIn("Net benefit", self.svg)

    def test_deterministic(self):
        self.assertEqual(self.svg, dca_svg(self.result))

    def test_y_min_override(self):
        clamped = dca_svg(self.result, y_min_override=-0.02)
        self.assertNotEqual(self.svg, clamped)

    def test_title_override(self):
        svg = dca_svg(self.result, title="Custom DCA")
        self.assertIn("Custom DCA", svg)

    def test_escaped_title(self):
        svg = dca_svg(self.result, title="Net <benefit> & risk")
        ET.fromstring(svg)
        self.assertIn("Net &lt;benefit&gt; &amp; risk", svg)

    def test_single_model(self):
        result = dca(self.y, {"only": self.new}, [0.1, 0.5])
        svg = dca_svg(result)
        ET.fromstring(svg)
        self.assertIn("only", svg)


if __name__ == "__main__":
    unittest.main()
