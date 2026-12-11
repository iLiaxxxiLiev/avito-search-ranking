import unittest

import numpy as np
import pandas as pd

from ranking.ensemble import blend_scores, component_scores


class BlendingTests(unittest.TestCase):
    def setUp(self):
        self.scores = pd.DataFrame(
            {"a": [1.0, 100.0, 3.0, 2.0], "b": [7.0, 3.0, 7.0, 7.0]},
            index=[19, 3, 10, 4],
        )
        self.ids = pd.Series(["x", "y", "x", "x"], index=self.scores.index)

    def test_constant_component_and_singleton(self):
        z = blend_scores(self.scores, self.ids)
        np.testing.assert_allclose(z, [-np.sqrt(1.5) / 2, 0, np.sqrt(1.5) / 2, 0])
        self.assertTrue(z.index.equals(self.ids.index))

    def test_rank_ties_use_average_rank(self):
        ranks = blend_scores(self.scores, self.ids, "rank")
        np.testing.assert_allclose(ranks, [0.5, 1, 5 / 6, 2 / 3])

    def test_independent_of_scale_and_other_searches(self):
        changed = self.scores.copy()
        changed["a"] = 20 * changed["a"] - 30
        changed.loc[3] = [-1e6, 100]
        for method in ("rank", "standard"):
            np.testing.assert_allclose(
                blend_scores(self.scores, self.ids, method), blend_scores(changed, self.ids, method)
            )

    def test_invalid_predictions(self):
        with self.assertRaises(ValueError):
            blend_scores(self.scores, self.ids.iloc[::-1])
        with self.assertRaises(ValueError):
            blend_scores(self.scores.assign(a=np.inf), self.ids)
        with self.assertRaises(ValueError):
            blend_scores(self.scores, self.ids, "unknown")

    def test_components_and_seeds(self):
        labels = pd.DataFrame({"search_id": ["a", "a", "b", "b"], "target": [0, 3, 0, 1]})
        features = pd.DataFrame({"pctr": [0.1, 0.3, 0.2, 0.8], "category": 1, "location_id": 2})
        predictions = component_scores(labels, features, features, (17, 42), models=("classic",))
        self.assertEqual(predictions.columns.tolist(), ["classic_17", "classic_42"])
        self.assertTrue(np.isfinite(predictions.to_numpy()).all())
        with self.assertRaises(ValueError):
            component_scores(labels, features, features, (42, 42))
        with self.assertRaises(ValueError):
            component_scores(labels, features, features, (42,), models=("unknown",))
