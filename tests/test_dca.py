import unittest

from clinical_predcal_cli.dca import (
    dca,
    parse_thresholds,
    threshold_grid,
    _net_benefit,
)
from clinical_predcal_cli.io import DataError


class GridTests(unittest.TestCase):
    def test_default_grid_size(self):
        grid = threshold_grid(0.01, 0.99, 0.01)
        self.assertEqual(len(grid), 99)
        self.assertEqual(grid[0], 0.01)
        self.assertEqual(grid[-1], 0.99)

    def test_step_five_points(self):
        grid = threshold_grid(0.1, 0.5, 0.1)
        self.assertEqual(grid, [0.1, 0.2, 0.3, 0.4, 0.5])

    def test_grid_is_sorted(self):
        grid = threshold_grid(0.02, 0.9, 0.07)
        self.assertEqual(grid, sorted(grid))

    def test_grid_rounding(self):
        grid = threshold_grid(0.0 + 0.01, 0.03, 0.01)
        self.assertEqual(grid, [0.01, 0.02, 0.03])

    def test_min_pt_bounds(self):
        with self.assertRaises(DataError):
            threshold_grid(0.0, 0.9, 0.01)

    def test_max_pt_bounds(self):
        with self.assertRaises(DataError):
            threshold_grid(0.1, 1.0, 0.01)

    def test_max_below_min(self):
        with self.assertRaises(DataError):
            threshold_grid(0.6, 0.4, 0.01)

    def test_step_not_positive(self):
        with self.assertRaises(DataError):
            threshold_grid(0.1, 0.9, 0.0)

    def test_step_too_large(self):
        with self.assertRaises(DataError):
            threshold_grid(0.1, 0.2, 0.5)

    def test_parse_thresholds(self):
        self.assertEqual(parse_thresholds("0.3, 0.1,0.2,0.1"), [0.1, 0.2, 0.3])

    def test_parse_thresholds_invalid(self):
        with self.assertRaises(DataError):
            parse_thresholds("0.1,abc")

    def test_parse_thresholds_out_of_range(self):
        with self.assertRaises(DataError):
            parse_thresholds("0.1,1.2")

    def test_parse_thresholds_empty(self):
        with self.assertRaises(DataError):
            parse_thresholds(" , ")


class NetBenefitTests(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(_net_benefit(10, 20, 100, 0.2), 0.1 - 0.2 * 0.25, places=14)

    def test_zero_threshold_odds(self):
        self.assertAlmostEqual(_net_benefit(10, 20, 100, 0.5), 0.1 - 0.2, places=14)


class DcaTests(unittest.TestCase):
    def setUp(self):
        self.y = [1, 1, 0, 0, 1, 0, 0, 1]
        self.model = [0.9, 0.8, 0.7, 0.2, 0.6, 0.4, 0.3, 0.1]

    def test_treat_none_is_zero(self):
        result = dca(self.y, {"m": self.model}, [0.2, 0.5])
        for row in result["treat_none"]:
            self.assertEqual(row["net_benefit"], 0.0)

    def test_treat_all_uses_prevalence(self):
        result = dca(self.y, {"m": self.model}, [0.5])
        row = result["treat_all"][0]
        self.assertEqual(row["tp"], 4)
        self.assertEqual(row["fp"], 4)
        self.assertAlmostEqual(row["net_benefit"], 0.0, places=14)

    def test_threshold_uses_greater_or_equal(self):
        y = [0, 1, 0, 1, 0, 1]
        p = [0.5, 0.5, 0.2, 0.2, 0.1, 0.1]
        result = dca(y, {"m": p}, [0.5])
        row = result["models"]["m"][0]
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 1)

    def test_net_benefit_matches_manual(self):
        result = dca(self.y, {"m": self.model}, [0.3])
        row = result["models"]["m"][0]
        tp = sum(1 for p, t in zip(self.model, self.y) if p >= 0.3 and t == 1)
        fp = sum(1 for p, t in zip(self.model, self.y) if p >= 0.3 and t == 0)
        expected = tp / 8 - fp / 8 * (0.3 / 0.7)
        self.assertAlmostEqual(row["net_benefit"], expected, places=14)

    def test_nia_matches_formula(self):
        result = dca(self.y, {"m": self.model}, [0.3])
        row = result["models"]["m"][0]
        all_row = result["treat_all"][0]
        expected = (row["net_benefit"] - all_row["net_benefit"]) / (0.3 / 0.7) * 100
        self.assertAlmostEqual(row["net_interventions_avoided"], expected, places=12)

    def test_perfect_model_beats_all(self):
        result = dca(self.y, {"perfect": [1.0 if t else 0.0 for t in self.y]}, [0.5])
        summary = result["summary"]["perfect"]
        self.assertGreater(summary["max_net_benefit"], 0.0)
        self.assertIsNotNone(summary["low"])

    def test_summary_ranges(self):
        grid = threshold_grid(0.1, 0.9, 0.1)
        result = dca(self.y, {"m": self.model}, grid)
        ranges = result["summary"]["m"]["ranges"]
        self.assertTrue(ranges)
        for low, high in ranges:
            self.assertLessEqual(low, high)

    def test_summary_threshold_count(self):
        grid = threshold_grid(0.1, 0.9, 0.1)
        result = dca(self.y, {"m": self.model}, grid)
        summary = result["summary"]["m"]
        expected = sum(
            1
            for row, all_row in zip(result["models"]["m"], result["treat_all"])
            if row["net_benefit"] > all_row["net_benefit"] + 1e-12
            and row["net_benefit"] > 1e-12
        )
        self.assertEqual(summary["n_thresholds_above_both"], expected)

    def test_multiple_models_present(self):
        result = dca(self.y, {"a": self.model, "b": [0.5] * 8}, [0.4])
        self.assertEqual(set(result["models"]), {"a", "b"})

    def test_models_share_thresholds(self):
        result = dca(self.y, {"a": self.model}, [0.2, 0.4])
        self.assertEqual(result["thresholds"], [0.2, 0.4])
        self.assertEqual(len(result["models"]["a"]), 2)

    def test_no_models_raises(self):
        with self.assertRaises(DataError):
            dca(self.y, {}, [0.5])

    def test_constant_outcome_raises(self):
        with self.assertRaises(DataError):
            dca([1] * 8, {"m": self.model}, [0.5])

    def test_probability_outside_range(self):
        with self.assertRaises(DataError):
            dca(self.y, {"m": [1.2] * 8}, [0.5])

    def test_length_mismatch(self):
        with self.assertRaises(DataError):
            dca(self.y, {"m": [0.5] * 7}, [0.5])

    def test_too_few_records(self):
        with self.assertRaises(DataError):
            dca([0, 1], {"m": [0.2, 0.8]}, [0.5])

    def test_non_binary_outcome(self):
        with self.assertRaises(DataError):
            dca([0, 1, 2, 0, 1, 0, 1, 1], {"m": self.model}, [0.5])

    def test_result_counts(self):
        result = dca(self.y, {"m": self.model}, [0.5])
        self.assertEqual(result["n"], 8)
        self.assertEqual(result["events"], 4)
        self.assertEqual(result["non_events"], 4)

    def test_rule_documented(self):
        result = dca(self.y, {"m": self.model}, [0.5])
        self.assertIn(">=", result["threshold_rule"])

    def test_deterministic(self):
        first = dca(self.y, {"m": self.model}, [0.2, 0.5])
        second = dca(self.y, {"m": self.model}, [0.2, 0.5])
        self.assertEqual(first["models"], second["models"])


if __name__ == "__main__":
    unittest.main()
