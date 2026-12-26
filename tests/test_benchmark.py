import unittest

import numpy as np
import pandas as pd

from research.benchmark import (
    NUMERIC,
    evaluate,
    features,
    fit_models,
    metrics,
    predict_models,
    split_sales,
    synthetic_sales,
)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sales = synthetic_sales()
        cls.split = split_sales(cls.sales)

    def test_deterministic_fixture(self):
        pd.testing.assert_frame_equal(self.sales, synthetic_sales())
        self.assertTrue(self.sales.property_id.duplicated().any())
        self.assertTrue(self.sales.building_m2.isna().any())

    def test_temporal_and_property_disjoint_holdout(self):
        train, test = self.split.train, self.split.test
        self.assertLess(train.sale_date.max(), test.sale_date.min())
        self.assertTrue(set(train.property_id).isdisjoint(test.property_id))
        self.assertTrue(test.property_id.is_unique)
        self.assertGreater(self.split.excluded_known_property, 0)
        self.assertGreater(self.split.excluded_repeat_future, 0)
        self.assertEqual(self.split.future_rows, len(test) + self.split.excluded_known_property
                         + self.split.excluded_repeat_future)

    def test_split_is_row_order_invariant(self):
        reverse = split_sales(self.sales.iloc[::-1])
        pd.testing.assert_frame_equal(self.split.train, reverse.train)
        pd.testing.assert_frame_equal(self.split.test, reverse.test)

    def test_training_only_imputation_and_unknown_categories(self):
        train, test = self.split.train, self.split.test
        models = fit_models(train)
        self.assertIn("new_zone", set(test.region.dropna()))
        self.assertNotIn("new_zone", set(train.region.dropna()))
        for model in models.values():
            prep = model.regressor_.steps[0][1]
            numeric = prep.named_transformers_["numeric"].steps[0][1]
            np.testing.assert_allclose(numeric.statistics_, features(train)[NUMERIC].median())
            categories = prep.named_transformers_["categorical"].steps[1][1].categories_
            self.assertNotIn("new_zone", categories[1])
            self.assertTrue(np.isfinite(model.predict(features(test))).all())

    def test_holdout_target_cannot_change_predictions(self):
        train, test = self.split.train, self.split.test
        before = predict_models(train, test)
        changed = test.copy()
        changed["price_aud"] *= 2
        after = predict_models(train, changed)
        pd.testing.assert_frame_equal(before[["median", "ridge", "rbf_svr"]],
                                      after[["median", "ridge", "rbf_svr"]])

    def test_identifier_and_target_are_not_features(self):
        columns = features(self.split.train).columns
        self.assertNotIn("price_aud", columns)
        self.assertNotIn("property_id", columns)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            split_sales(pd.concat([self.sales, self.sales.iloc[:1]]))
        bad = self.sales.copy()
        bad.loc[0, "price_aud"] = -1
        with self.assertRaises(ValueError):
            split_sales(bad)
        bad = self.sales.copy()
        bad.loc[0, "land_m2"] = np.inf
        with self.assertRaises(ValueError):
            split_sales(bad)
        with self.assertRaises(ValueError):
            split_sales(self.sales, "2030-01-01")

    def test_metrics_and_group_accounting(self):
        sample = pd.DataFrame({"region": ["x", "y"], "actual": [100, 200],
                               "median": [100, 100], "ridge": [100, 200],
                               "rbf_svr": [150, 150]})
        score = metrics(sample)
        self.assertEqual(score["all"]["median"]["mae_aud"], 50)
        self.assertAlmostEqual(score["all"]["median"]["rmse_aud"], np.sqrt(5000))
        self.assertEqual(score["all"]["ridge"]["r2"], 1)
        self.assertIsNone(score["region:x"]["ridge"]["r2"])
        summary, prediction = evaluate()
        self.assertEqual(summary["test_rows"], len(prediction))
        for model in ["median", "ridge", "rbf_svr"]:
            self.assertEqual(sum(v[model]["rows"] for k, v in summary["metrics"].items()
                                 if k != "all"), len(prediction))
            self.assertTrue(np.isfinite(prediction[model]).all())


if __name__ == "__main__":
    unittest.main()
