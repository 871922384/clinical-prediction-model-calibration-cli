import math
import unittest

from clinical_predcal_cli._stats import (
    FitError,
    chi2_sf,
    covariance,
    fit_logistic,
    logit,
    mean,
    midranks,
    norm_sf,
    quantile,
    quantile_type7,
    sigmoid,
    two_sided_normal_p,
    variance,
    z_for_level,
)


class SigmoidAndLogitTests(unittest.TestCase):
    def test_sigmoid_zero(self):
        self.assertEqual(sigmoid(0.0), 0.5)

    def test_sigmoid_symmetric(self):
        self.assertAlmostEqual(sigmoid(2.5) + sigmoid(-2.5), 1.0, places=15)

    def test_sigmoid_large_positive(self):
        self.assertAlmostEqual(sigmoid(50.0), 1.0, places=15)

    def test_sigmoid_large_negative(self):
        self.assertAlmostEqual(sigmoid(-50.0), 0.0, places=15)

    def test_sigmoid_no_overflow(self):
        self.assertTrue(math.isfinite(sigmoid(1000.0)))
        self.assertTrue(math.isfinite(sigmoid(-1000.0)))

    def test_logit_roundtrip(self):
        for p in (0.01, 0.2, 0.5, 0.77, 0.99):
            self.assertAlmostEqual(sigmoid(logit(p)), p, places=14)

    def test_logit_rejects_zero(self):
        with self.assertRaises(ValueError):
            logit(0.0)

    def test_logit_rejects_one(self):
        with self.assertRaises(ValueError):
            logit(1.0)


class NormalTests(unittest.TestCase):
    def test_z_for_95(self):
        self.assertAlmostEqual(z_for_level(0.95), 1.959963984540054, places=14)

    def test_z_for_90(self):
        self.assertAlmostEqual(z_for_level(0.90), 1.6448536269514722, places=14)

    def test_z_for_level_invalid(self):
        with self.assertRaises(ValueError):
            z_for_level(1.2)

    def test_norm_sf_zero(self):
        self.assertEqual(norm_sf(0.0), 0.5)

    def test_norm_sf_196(self):
        self.assertAlmostEqual(norm_sf(1.959963984540054), 0.025, places=14)

    def test_two_sided_p_one(self):
        self.assertAlmostEqual(two_sided_normal_p(1.0), 0.31731050786291415, places=14)

    def test_two_sided_p_symmetric(self):
        self.assertEqual(two_sided_normal_p(2.0), two_sided_normal_p(-2.0))


class ChiSquareTests(unittest.TestCase):
    def test_df1_critical(self):
        self.assertAlmostEqual(chi2_sf(3.841458820694124, 1), 0.05, places=13)

    def test_df8_critical(self):
        self.assertAlmostEqual(chi2_sf(15.50731305586545, 8), 0.05, places=12)

    def test_df2_critical(self):
        self.assertAlmostEqual(chi2_sf(5.991464547107979, 2), 0.05, places=13)

    def test_zero_statistic(self):
        self.assertEqual(chi2_sf(0.0, 3), 1.0)

    def test_negative_statistic(self):
        self.assertEqual(chi2_sf(-2.0, 3), 1.0)

    def test_large_statistic(self):
        self.assertLess(chi2_sf(500.0, 2), 1e-100)

    def test_invalid_df(self):
        with self.assertRaises(ValueError):
            chi2_sf(1.0, 0)

    def test_monotone(self):
        values = [chi2_sf(x, 5) for x in (0.5, 1.0, 2.0, 5.0, 10.0)]
        self.assertEqual(values, sorted(values, reverse=True))


class QuantileTests(unittest.TestCase):
    def test_type7_quartile(self):
        self.assertAlmostEqual(quantile([1.0, 2.0, 3.0, 4.0], 0.25), 1.75, places=14)

    def test_type7_median(self):
        self.assertAlmostEqual(quantile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5, places=14)

    def test_type7_median_odd(self):
        self.assertEqual(quantile([1.0, 2.0, 3.0], 0.5), 2.0)

    def test_type7_endpoints(self):
        self.assertEqual(quantile([5.0, 7.0, 9.0], 0.0), 5.0)
        self.assertEqual(quantile([5.0, 7.0, 9.0], 1.0), 9.0)

    def test_type7_interpolation(self):
        self.assertAlmostEqual(
            quantile_type7([0.0, 10.0], 0.3), 3.0, places=14
        )

    def test_single_value(self):
        self.assertEqual(quantile([4.2], 0.9), 4.2)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            quantile([], 0.5)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            quantile_type7([1.0, 2.0], 1.5)


class RankTests(unittest.TestCase):
    def test_midranks_no_ties(self):
        self.assertEqual(midranks([3.0, 1.0, 2.0]), [3.0, 1.0, 2.0])

    def test_midranks_ties(self):
        self.assertEqual(midranks([1.0, 2.0, 2.0, 3.0]), [1.0, 2.5, 2.5, 4.0])

    def test_midranks_all_tied(self):
        self.assertEqual(midranks([5.0, 5.0, 5.0]), [2.0, 2.0, 2.0])

    def test_midranks_preserves_order(self):
        values = [10.0, -1.0, 4.0, 4.0, 8.0]
        ranks = midranks(values)
        self.assertGreater(ranks[0], ranks[4])
        self.assertEqual(ranks[2], ranks[3])


class SummaryTests(unittest.TestCase):
    def test_mean(self):
        self.assertAlmostEqual(mean([1.0, 2.0, 3.0]), 2.0, places=15)

    def test_mean_empty(self):
        with self.assertRaises(ValueError):
            mean([])

    def test_variance_sample(self):
        self.assertAlmostEqual(variance([1.0, 2.0, 3.0, 4.0]), 5.0 / 3.0, places=15)

    def test_variance_invalid(self):
        with self.assertRaises(ValueError):
            variance([1.0])

    def test_covariance_identical(self):
        values = [1.0, 2.0, 4.0, 8.0]
        self.assertAlmostEqual(covariance(values, values), variance(values), places=14)

    def test_covariance_anticorrelated(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        ys = [-1.0, -2.0, -3.0, -4.0]
        self.assertAlmostEqual(covariance(xs, ys), -variance(xs), places=14)

    def test_covariance_length_mismatch(self):
        with self.assertRaises(ValueError):
            covariance([1.0, 2.0], [1.0])


class LogisticFitTests(unittest.TestCase):
    def test_recovers_simple_coefficients(self):
        # Deterministic construction with an intercept-only offset.
        rows = [[1.0] for _ in range(6)]
        y = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        beta, cov, iterations = fit_logistic(rows, y)
        self.assertAlmostEqual(beta[0], 0.6931471805599453, places=10)
        self.assertAlmostEqual(math.sqrt(cov[0][0]), 0.8660254037844386, places=8)
        self.assertGreaterEqual(iterations, 1)

    def test_offset_matches_glm(self):
        # Values cross-checked against R glm(y ~ 1, offset = qlogis(p)).
        p = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.4]
        y = [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        beta, cov, _ = fit_logistic([[1.0] for _ in p], y, offset=[logit(v) for v in p])
        self.assertAlmostEqual(beta[0], 0.7676625116, places=8)
        self.assertGreater(cov[0][0], 0.0)

    def test_separation_raises(self):
        rows = [[1.0, float(i)] for i in range(6)]
        y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        with self.assertRaises(FitError):
            fit_logistic(rows, y)

    def test_constant_outcome_raises(self):
        rows = [[1.0] for _ in range(5)]
        with self.assertRaises(FitError):
            fit_logistic(rows, [1.0] * 5)

    def test_length_mismatch(self):
        with self.assertRaises(FitError):
            fit_logistic([[1.0], [1.0]], [0.0])

    def test_two_parameter_recovery(self):
        # Logit-scale model with known coefficients; check approximate recovery.
        beta_true = (-0.4, 0.8)
        xs = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5] * 8
        y = []
        for index, x in enumerate(xs):
            eta = beta_true[0] + beta_true[1] * x
            probability = sigmoid(eta)
            y.append(1.0 if (index * 37) % 100 < probability * 100 else 0.0)
        beta, cov, _ = fit_logistic([[1.0, x] for x in xs], y)
        self.assertLess(abs(beta[0] - beta_true[0]), 0.35)
        self.assertLess(abs(beta[1] - beta_true[1]), 0.25)
        self.assertGreater(cov[1][1], 0.0)


if __name__ == "__main__":
    unittest.main()
