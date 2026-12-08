import unittest

import numpy as np

from forecast import backtest, conformal_radius, features, simulate


class ForecastTests(unittest.TestCase):
    def test_features_do_not_read_current_or_future_orders(self):
        actual, promo = simulate(n=35)
        day = 25
        changed = actual.copy()
        changed[day:] = -9999
        self.assertEqual(features(actual, day, promo[day]), features(changed, day, promo[day]))
        self.assertEqual(features(actual[:day], day, promo[day]), features(actual, day, promo[day]))

    def test_drift_does_not_change_train_or_calibration_data(self):
        normal, promotions = simulate()
        drift, drift_promotions = simulate(drift=True)
        np.testing.assert_array_equal(normal[:980], drift[:980])
        np.testing.assert_array_equal(promotions, drift_promotions)

    def test_conformal_rank_and_insufficient_calibration(self):
        self.assertEqual(conformal_radius(range(10)), 9)
        with self.assertRaises(ValueError):
            conformal_radius([1, 2])

    def test_end_to_end_output_and_segments(self):
        metrics, rows = backtest()
        self.assertEqual(len(rows), 140)
        self.assertEqual(metrics["promotion"]["days"] + metrics["regular"]["days"], len(rows))
        self.assertEqual([row[0] for row in rows], sorted({row[0] for row in rows}))
        self.assertTrue(all(0 <= low <= pred <= high for _, _, _, _, pred, low, high in rows))
        self.assertTrue(0 <= metrics["overall"]["interval_coverage"] <= 1)


if __name__ == "__main__":
    unittest.main()
