import csv
import math
import unittest
from pathlib import Path

from clinical_predcal_cli.calibration import (
    binned_curve,
    calibrate,
    calibration_error,
    delong,
    delong_paired,
    quantile_breaks,
    wilson_interval,
)
from clinical_predcal_cli.io import DataError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "predcal_synthetic.csv"


def load_example(column: str = "p_old") -> tuple[list[float], list[float]]:
    with EXAMPLE.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [float(row[column]) for row in rows], [float(row["y"]) for row in rows]


class GoldenValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.y = load_example("p_old")
        cls.result = calibrate(cls.p, cls.y)

    def test_citl(self):
        self.assertAlmostEqual(
            self.result["citl"]["intercept"], 0.2482105022996198, places=10
        )

    def test_citl_se(self):
        self.assertAlmostEqual(self.result["citl"]["se"], 0.08825074712817607, places=10)

    def test_weak_intercept(self):
        self.assertAlmostEqual(
            self.result["weak_calibration"]["intercept"], 0.25206754308826834, places=10
        )

    def test_weak_slope(self):
        self.assertAlmostEqual(
            self.result["weak_calibration"]["slope"], 1.0090283699132514, places=10
        )

    def test_weak_slope_se(self):
        self.assertAlmostEqual(
            self.result["weak_calibration"]["se_slope"], 0.11962336120383078, places=9
        )

    def test_oe_ratio(self):
        expected = sum(self.p)
        self.assertAlmostEqual(self.result["oe_ratio"]["observed"], 269.0)
        self.assertAlmostEqual(self.result["oe_ratio"]["expected"], expected, places=10)
        self.assertAlmostEqual(
            self.result["oe_ratio"]["ratio"], 269.0 / expected, places=12
        )

    def test_brier(self):
        self.assertAlmostEqual(
            self.result["brier"]["brier"], 0.21627954266134675, places=12
        )

    def test_scaled_brier(self):
        self.assertAlmostEqual(
            self.result["brier"]["scaled_brier"], 0.12554458879721442, places=12
        )

    def test_spiegelhalter_z(self):
        self.assertAlmostEqual(
            self.result["spiegelhalter"]["z"], 1.2789423993704068, places=11
        )

    def test_spiegelhalter_p(self):
        self.assertAlmostEqual(
            self.result["spiegelhalter"]["p_value"], 0.20091734042065512, places=11
        )

    def test_hosmer_lemeshow_chi2(self):
        self.assertAlmostEqual(
            self.result["hosmer_lemeshow"]["chi2"], 15.208434835203297, places=9
        )

    def test_hosmer_lemeshow_p(self):
        self.assertAlmostEqual(
            self.result["hosmer_lemeshow"]["p_value"], 0.05521706002431075, places=9
        )

    def test_auc(self):
        self.assertAlmostEqual(self.result["auc"]["auc"], 0.7129572434551151, places=12)

    def test_auc_delong_se(self):
        self.assertAlmostEqual(self.result["auc"]["se"], 0.020986097652626927, places=12)

    def test_ici(self):
        self.assertAlmostEqual(
            self.result["calibration_error"]["ici"], 0.057554604458787656, places=12
        )

    def test_emax(self):
        self.assertAlmostEqual(
            self.result["calibration_error"]["emax"], 0.162240089, places=9
        )


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.y = load_example("p_old")
        cls.result = calibrate(cls.p, cls.y)

    def test_groups_count(self):
        self.assertEqual(len(self.result["bins"]), 10)

    def test_bin_members_sum_to_n(self):
        self.assertEqual(sum(entry["n"] for entry in self.result["bins"]), len(self.p))

    def test_bin_observed_events_sum(self):
        self.assertAlmostEqual(
            sum(entry["observed_events"] for entry in self.result["bins"]), 269.0
        )

    def test_bins_ordered_by_prediction(self):
        means = [entry["mean_predicted"] for entry in self.result["bins"]]
        self.assertEqual(means, sorted(means))

    def test_hl_terms_match_bins(self):
        self.assertEqual(len(self.result["hosmer_lemeshow"]["terms"]), 10)

    def test_hl_df(self):
        self.assertEqual(self.result["hosmer_lemeshow"]["df"], 8)

    def test_error_ordering(self):
        error = self.result["calibration_error"]
        self.assertGreaterEqual(error["emax"], error["e90"])
        self.assertGreaterEqual(error["e90"], error["e50"])
        self.assertGreaterEqual(error["e50"], 0.0)

    def test_ici_between_e50_and_emax(self):
        error = self.result["calibration_error"]
        self.assertGreaterEqual(error["ici"], error["e50"])
        self.assertLessEqual(error["ici"], error["emax"])

    def test_method_documented(self):
        self.assertIn("quantile-grouped", self.result["calibration_error"]["method"])

    def test_no_warnings_on_clean_data(self):
        self.assertEqual(self.result["warnings"], [])

    def test_ci_level_recorded(self):
        self.assertEqual(self.result["ci_level"], 0.95)

    def test_repeated_run_is_identical(self):
        again = calibrate(self.p, self.y)
        self.assertEqual(again["brier"], self.result["brier"])
        self.assertEqual(again["auc"]["auc"], self.result["auc"]["auc"])


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.y = load_example("p_new")

    def test_ci_level_changes_width(self):
        wide = calibrate(self.p, self.y, ci_level=0.95)
        narrow = calibrate(self.p, self.y, ci_level=0.80)
        wide_width = wide["citl"]["ci_high"] - wide["citl"]["ci_low"]
        narrow_width = narrow["citl"]["ci_high"] - narrow["citl"]["ci_low"]
        self.assertGreater(wide_width, narrow_width)

    def test_slope_wald_consistent(self):
        result = calibrate(self.p, self.y)
        slope = result["weak_calibration"]
        z = (slope["slope"] - 1.0) / slope["se_slope"]
        self.assertAlmostEqual(z, slope["slope_z"], places=12)

    def test_ci_symmetric_around_estimate(self):
        result = calibrate(self.p, self.y)
        citl = result["citl"]
        self.assertAlmostEqual(
            citl["ci_high"] - citl["intercept"], citl["intercept"] - citl["ci_low"], places=12
        )

    def test_oe_ci_log_scale(self):
        result = calibrate(self.p, self.y)
        oe = result["oe_ratio"]
        log_se = 1.0 / math.sqrt(oe["observed"])
        expected_low = oe["ratio"] * math.exp(-1.959963984540054 * log_se)
        self.assertAlmostEqual(oe["ci_low"], expected_low, places=12)

    def test_auc_ci_contains_estimate(self):
        auc = calibrate(self.p, self.y)["auc"]
        self.assertLessEqual(auc["ci_low"], auc["auc"])
        self.assertGreaterEqual(auc["ci_high"], auc["auc"])

    def test_groups_parameter(self):
        result = calibrate(self.p, self.y, groups=5)
        self.assertEqual(len(result["bins"]), 5)
        self.assertEqual(result["hosmer_lemeshow"]["df"], 3)


class BinningTests(unittest.TestCase):
    def test_quantile_breaks_type7(self):
        breaks = quantile_breaks([float(i) for i in range(11)], 10)
        self.assertEqual(len(breaks), 11)
        self.assertEqual(breaks[0], 0.0)
        self.assertEqual(breaks[-1], 10.0)

    def test_tied_predictions_collapse_groups(self):
        p = [0.2] * 20 + [0.4] * 20 + [0.6] * 20
        y = [0.0, 1.0] * 30
        bins, warnings = binned_curve(p, y, 10)
        self.assertEqual(len(bins), 2)
        self.assertTrue(warnings)

    def test_all_tied_predictions_raise(self):
        with self.assertRaises(DataError):
            binned_curve([0.5] * 20, [0, 1] * 10, 10)

    def test_groups_below_two(self):
        with self.assertRaises(DataError):
            quantile_breaks([0.1, 0.2, 0.3], 1)

    def test_wilson_known_interval(self):
        low, high = wilson_interval(5, 10)
        self.assertAlmostEqual(low, 0.23659309051256405, places=12)
        self.assertAlmostEqual(high, 0.7634069094874360, places=12)

    def test_wilson_zero_events(self):
        low, high = wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_wilson_all_events(self):
        low, high = wilson_interval(10, 10)
        self.assertEqual(high, 1.0)
        self.assertLess(low, 1.0)

    def test_wilson_requires_n(self):
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)

    def test_calibration_error_interpolation(self):
        bins, _ = binned_curve([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0, 0, 1, 1, 1, 1], 3)
        result = calibration_error([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], bins)
        self.assertGreaterEqual(result["emax"], result["ici"])


class DelongTests(unittest.TestCase):
    def test_perfect_separation(self):
        result = delong([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(result["auc"], 1.0)

    def test_reversed_scores(self):
        result = delong([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
        self.assertEqual(result["auc"], 0.0)

    def test_all_tied_scores(self):
        result = delong([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5])
        self.assertEqual(result["auc"], 0.5)

    def test_tie_counts_half(self):
        result = delong([0, 1], [0.5, 0.5])
        self.assertEqual(result["auc"], 0.5)

    def test_counts(self):
        result = delong([0, 1, 1, 0, 1], [0.1, 0.4, 0.6, 0.7, 0.9])
        self.assertEqual(result["n_events"], 3)
        self.assertEqual(result["n_non_events"], 2)

    def test_single_class_raises(self):
        with self.assertRaises(DataError):
            delong([0, 0, 0], [0.1, 0.2, 0.3])

    def test_se_requires_two_per_class(self):
        result = delong([0, 1], [0.2, 0.8])
        self.assertIsNone(result["se"])

    def test_paired_delta_positive_when_b_better(self):
        y = [0, 0, 0, 0, 1, 1, 1, 1]
        old = [0.4, 0.45, 0.5, 0.55, 0.5, 0.55, 0.6, 0.65]
        new = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
        result = delong_paired(y, old, new)
        self.assertGreater(result["delta"], 0.0)
        self.assertGreater(result["se"], 0.0)

    def test_paired_length_mismatch(self):
        with self.assertRaises(DataError):
            delong_paired([0, 1], [0.2, 0.8], [0.3])

    def test_paired_identical_models(self):
        y = [0, 0, 1, 1, 0, 1]
        scores = [0.2, 0.3, 0.6, 0.7, 0.4, 0.8]
        result = delong_paired(y, scores, scores)
        self.assertEqual(result["delta"], 0.0)
        self.assertAlmostEqual(result["se"], 0.0, places=12)


class ValidationTests(unittest.TestCase):
    def test_probability_zero_rejected(self):
        with self.assertRaises(DataError):
            calibrate([0.0, 0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1, 1])

    def test_probability_one_rejected(self):
        with self.assertRaises(DataError):
            calibrate([0.2, 0.4, 0.6, 0.8, 1.0], [0, 0, 1, 1, 1])

    def test_constant_outcome_rejected(self):
        with self.assertRaises(DataError):
            calibrate([0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 0, 0])

    def test_too_few_records(self):
        with self.assertRaises(DataError):
            calibrate([0.2, 0.8], [0, 1])

    def test_length_mismatch(self):
        with self.assertRaises(DataError):
            calibrate([0.2, 0.4, 0.6, 0.8, 0.5], [0, 1])

    def test_non_binary_outcome(self):
        with self.assertRaises(DataError):
            calibrate([0.2, 0.4, 0.6, 0.8, 0.5], [0, 1, 2, 1, 0])


if __name__ == "__main__":
    unittest.main()
