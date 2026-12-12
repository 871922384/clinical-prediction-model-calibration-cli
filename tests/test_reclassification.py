import csv
import unittest
from pathlib import Path

from clinical_predcal_cli.io import DataError
from clinical_predcal_cli.reclassification import (
    categorical_nri,
    continuous_nri,
    idi,
    reclassification,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "predcal_synthetic.csv"


def load_example() -> tuple[list[float], list[float], list[float]]:
    with EXAMPLE.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [float(row["y"]) for row in rows],
        [float(row["p_old"]) for row in rows],
        [float(row["p_new"]) for row in rows],
    )


class ContinuousNriTests(unittest.TestCase):
    def test_all_events_up(self):
        y = [1, 1, 1, 0, 0, 0]
        old = [0.2, 0.4, 0.6, 0.2, 0.4, 0.6]
        new = [0.3, 0.5, 0.7, 0.3, 0.5, 0.7]
        result = continuous_nri(y, old, new)
        self.assertEqual(result["nri_plus"], 1.0)
        self.assertEqual(result["nri_minus"], -1.0)
        self.assertAlmostEqual(result["nri"], 0.0, places=14)

    def test_zero_variance_gives_no_p_value(self):
        y = [1, 1, 0, 0]
        old = [0.2, 0.4, 0.2, 0.4]
        new = [0.3, 0.5, 0.3, 0.5]
        result = continuous_nri(y, old, new)
        self.assertEqual(result["se"], 0.0)
        self.assertIsNone(result["p_value"])

    def test_mixed_movements(self):
        y = [1, 1, 1, 0, 0, 0]
        old = [0.2, 0.4, 0.6, 0.2, 0.4, 0.6]
        new = [0.3, 0.3, 0.7, 0.3, 0.5, 0.5]
        result = continuous_nri(y, old, new)
        self.assertAlmostEqual(result["nri_plus"], 1.0 / 3.0, places=14)
        self.assertAlmostEqual(result["nri_minus"], -1.0 / 3.0, places=14)

    def test_counts(self):
        y = [1, 1, 1, 0, 0, 0]
        old = [0.2, 0.4, 0.6, 0.2, 0.4, 0.6]
        new = [0.3, 0.3, 0.7, 0.3, 0.5, 0.5]
        result = continuous_nri(y, old, new)
        self.assertEqual(result["up_events"], 2)
        self.assertEqual(result["down_events"], 1)
        self.assertEqual(result["up_non_events"], 2)
        self.assertEqual(result["down_non_events"], 1)

    def test_se_combines_components(self):
        y = [1, 1, 1, 0, 0, 0]
        old = [0.2, 0.4, 0.6, 0.2, 0.4, 0.6]
        new = [0.3, 0.3, 0.7, 0.3, 0.5, 0.5]
        result = continuous_nri(y, old, new)
        expected = (result["se_plus"] ** 2 + result["se_minus"] ** 2) ** 0.5
        self.assertAlmostEqual(result["se"], expected, places=14)

    def test_golden_values(self):
        y, old, new = load_example()
        result = continuous_nri(y, old, new)
        self.assertAlmostEqual(result["nri"], 0.3398960006289379, places=11)
        self.assertAlmostEqual(result["se"], 0.0778230652304264, places=11)

    def test_no_change_zero(self):
        y = [1, 0, 1, 0]
        scores = [0.2, 0.4, 0.6, 0.8]
        result = continuous_nri(y, scores, scores)
        self.assertEqual(result["nri"], 0.0)


class CategoricalNriTests(unittest.TestCase):
    def test_nri_components(self):
        y = [1, 1, 1, 0, 0, 0]
        old = [0.10, 0.40, 0.40, 0.10, 0.10, 0.40]
        new = [0.40, 0.50, 0.20, 0.10, 0.50, 0.40]
        result = categorical_nri(y, old, new, [0.3])
        self.assertAlmostEqual(result["nri_plus"], 0.0, places=14)
        self.assertAlmostEqual(result["nri_minus"], -1.0 / 3.0, places=14)

    def test_tables_sum_to_events(self):
        y, old, new = load_example()
        result = categorical_nri(y, old, new, [0.1, 0.2])
        total = sum(sum(row) for row in result["tables"]["events"]["counts"])
        self.assertEqual(total, 269)

    def test_tables_sum_to_non_events(self):
        y, old, new = load_example()
        result = categorical_nri(y, old, new, [0.1, 0.2])
        total = sum(sum(row) for row in result["tables"]["non_events"]["counts"])
        self.assertEqual(total, 331)

    def test_tables_square(self):
        y, old, new = load_example()
        result = categorical_nri(y, old, new, [0.1, 0.2])
        for table in ("events", "non_events"):
            counts = result["tables"][table]["counts"]
            self.assertEqual(len(counts), 3)
            for row in counts:
                self.assertEqual(len(row), 3)

    def test_cutoff_is_right_closed(self):
        y = [0, 1, 0, 1]
        old = [0.1, 0.1, 0.4, 0.4]
        new = [0.1, 0.4, 0.4, 0.4]
        result = categorical_nri(y, old, new, [0.1])
        # p = 0.1 sits in the lowest category (right-closed bins), so only the
        # second event, which moves from 0.1 to 0.4, is reclassified upward.
        self.assertEqual(result["up_events"], 1)
        self.assertEqual(result["down_events"], 0)

    def test_one_cutoff_two_categories(self):
        y, old, new = load_example()
        result = categorical_nri(y, old, new, [0.2])
        self.assertEqual(len(result["categories"]), 2)

    def test_categories_sorted(self):
        y, old, new = load_example()
        result = categorical_nri(y, old, new, [0.3, 0.1])
        self.assertEqual(result["cutoffs"], [0.1, 0.3])

    def test_golden_values(self):
        y, old, new = load_example()
        result = categorical_nri(y, old, new, [0.1, 0.2])
        self.assertAlmostEqual(result["nri"], 0.02858298049169465, places=11)
        self.assertAlmostEqual(result["se"], 0.03087157221964648, places=11)

    def test_cutoff_zero_rejected(self):
        y, old, new = load_example()
        with self.assertRaises(DataError):
            categorical_nri(y, old, new, [0.0])

    def test_cutoff_one_rejected(self):
        y, old, new = load_example()
        with self.assertRaises(DataError):
            categorical_nri(y, old, new, [1.0])

    def test_no_cutoffs_rejected(self):
        y, old, new = load_example()
        with self.assertRaises(DataError):
            categorical_nri(y, old, new, [])


class IdiTests(unittest.TestCase):
    def test_hand_computed(self):
        y = [1, 1, 0, 0]
        old = [0.6, 0.7, 0.3, 0.2]
        new = [0.7, 0.8, 0.25, 0.15]
        result = idi(y, old, new)
        self.assertAlmostEqual(result["slope_old"], 0.4, places=14)
        self.assertAlmostEqual(result["slope_new"], 0.55, places=14)
        self.assertAlmostEqual(result["idi"], 0.15, places=14)

    def test_relative_idi(self):
        y = [1, 1, 0, 0]
        old = [0.6, 0.7, 0.3, 0.2]
        new = [0.7, 0.8, 0.25, 0.15]
        result = idi(y, old, new)
        self.assertAlmostEqual(result["relative_idi"], 0.15 / 0.4, places=13)

    def test_se_formula(self):
        y = [1, 1, 0, 0]
        old = [0.6, 0.7, 0.3, 0.2]
        new = [0.7, 0.8, 0.25, 0.15]
        result = idi(y, old, new)
        self.assertAlmostEqual(result["se"], 0.0, places=14)

    def test_golden_values(self):
        y, old, new = load_example()
        result = idi(y, old, new)
        self.assertAlmostEqual(result["idi"], 0.05267063591099175, places=11)
        self.assertAlmostEqual(result["se"], 0.010890661103455483, places=11)


class FullReclassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.old, cls.new = load_example()
        cls.result = reclassification(cls.y, cls.old, cls.new, cutoffs=[0.1, 0.2])

    def test_dauc_delta(self):
        self.assertAlmostEqual(self.result["dauc"]["delta"], 0.04043172093127734, places=11)

    def test_dauc_se(self):
        self.assertAlmostEqual(self.result["dauc"]["se"], 0.015487090740116699, places=11)

    def test_dauc_p_value(self):
        self.assertAlmostEqual(self.result["dauc"]["p_value"], 0.009036440203101936, places=10)

    def test_auc_pair(self):
        self.assertLess(self.result["dauc"]["auc_a"], self.result["dauc"]["auc_b"])

    def test_categorical_present_with_cutoffs(self):
        self.assertIsNotNone(self.result["categorical_nri"])

    def test_categorical_absent_without_cutoffs(self):
        result = reclassification(self.y, self.old, self.new)
        self.assertIsNone(result["categorical_nri"])

    def test_counts(self):
        self.assertEqual(self.result["events"], 269)
        self.assertEqual(self.result["non_events"], 331)

    def test_warning_when_no_movement(self):
        y = [1, 1, 0, 0, 1, 0]
        scores = [0.5] * 6
        result = reclassification(y, scores, scores, cutoffs=[0.3])
        self.assertTrue(result["warnings"])

    def test_validation_constant_outcome(self):
        with self.assertRaises(DataError):
            reclassification([0] * 6, [0.2] * 6, [0.3] * 6)

    def test_validation_probability_boundary(self):
        with self.assertRaises(DataError):
            reclassification([0, 1, 0, 1, 0, 1], [0.0] * 6, [0.3] * 6)

    def test_validation_length(self):
        with self.assertRaises(DataError):
            reclassification([0, 1, 0, 1, 0, 1], [0.2] * 5, [0.3] * 6)

    def test_validation_too_few(self):
        with self.assertRaises(DataError):
            reclassification([0, 1], [0.2, 0.8], [0.3, 0.9])

    def test_ci_level_90(self):
        result = reclassification(self.y, self.old, self.new, ci_level=0.90)
        self.assertEqual(result["ci_level"], 0.90)
        width_90 = result["continuous_nri"]["ci_high"] - result["continuous_nri"]["ci_low"]
        self.assertGreater(width_90, 0.0)

    def test_deterministic(self):
        again = reclassification(self.y, self.old, self.new, cutoffs=[0.1, 0.2])
        self.assertEqual(again["idi"]["idi"], self.result["idi"]["idi"])


if __name__ == "__main__":
    unittest.main()
