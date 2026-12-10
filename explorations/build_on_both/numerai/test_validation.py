import unittest

import numpy as np
import pandas as pd

from cv import TimeSeriesSplitGroups
from submit import _purge_eras_for_target, neutralize


class EraSplitTests(unittest.TestCase):
    def test_numeric_era_suffixes_are_sorted_chronologically(self):
        eras = np.repeat([f"era{i}" for i in range(1, 12)], 2)
        folds = list(TimeSeriesSplitGroups(n_splits=4, purge=1).split(np.zeros((len(eras), 1)), groups=eras))
        train_eras = set(eras[folds[0][0]])
        test_eras = set(eras[folds[0][1]])
        self.assertEqual(train_eras, {"era1", "era2"})
        self.assertEqual(test_eras, {"era4", "era5"})
        self.assertLess(max(int(x[3:]) for x in train_eras), min(int(x[3:]) for x in test_eras))

    def test_non_numeric_era_labels_preserve_first_seen_order(self):
        eras = np.repeat(["alpha", "beta", "gamma", "delta"], 2)
        train, test = next(TimeSeriesSplitGroups(n_splits=3, purge=0).split(np.zeros((8, 1)), groups=eras))
        self.assertEqual(set(eras[train]), {"alpha"})
        self.assertEqual(set(eras[test]), {"beta"})

    def test_default_purge_covers_twenty_day_targets(self):
        self.assertEqual(TimeSeriesSplitGroups().purge, 8)

    def test_rejects_insufficient_groups_and_invalid_configuration(self):
        with self.assertRaises(ValueError):
            TimeSeriesSplitGroups(n_splits=0)
        with self.assertRaises(ValueError):
            TimeSeriesSplitGroups(purge=-1)
        with self.assertRaisesRegex(ValueError, "distinct eras"):
            list(TimeSeriesSplitGroups(n_splits=3).split(np.zeros((4, 1)), groups=["era1", "era2", "era3", "era3"]))


class TargetPurgeTests(unittest.TestCase):
    def test_target_horizon_selects_documented_purge(self):
        self.assertEqual(_purge_eras_for_target("target"), 8)
        self.assertEqual(_purge_eras_for_target("target_teager2b_20"), 8)
        self.assertEqual(_purge_eras_for_target("target_jupiter_60"), 16)


class NeutralizationTests(unittest.TestCase):
    def test_full_neutralization_is_orthogonal_to_feature_space(self):
        rng = np.random.default_rng(7)
        features = pd.DataFrame(np.column_stack([np.ones(500), rng.normal(size=(500, 8))]))
        predictions = pd.Series(features.to_numpy() @ rng.normal(size=9) + rng.normal(size=500))
        result = neutralize(predictions, features, 1.0)
        np.testing.assert_allclose(features.to_numpy().T @ result.to_numpy(), 0.0, atol=1e-8)

    def test_partial_neutralization_retains_unexplained_component(self):
        features = pd.DataFrame({"x": np.linspace(-1, 1, 100)})
        predictions = pd.Series(3 * features["x"].to_numpy() + np.sin(np.arange(100)))
        full = neutralize(predictions, features, 1.0)
        half = neutralize(predictions, features, 0.5)
        self.assertGreater(abs((features.to_numpy().T @ half.to_numpy()).item()), abs((features.to_numpy().T @ full.to_numpy()).item()) + 1e-8)

    def test_invalid_proportion_is_rejected(self):
        features = pd.DataFrame({"x": [0.0, 1.0]})
        predictions = pd.Series([0.0, 1.0])
        with self.assertRaises(ValueError):
            neutralize(predictions, features, 1.1)


if __name__ == "__main__":
    unittest.main()
