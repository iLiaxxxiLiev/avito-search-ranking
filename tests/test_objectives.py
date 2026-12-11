import unittest
from math import log2

import numpy as np
import pandas as pd

from ranking.models.catboost_ranker import fit_prepared, training_rows
from ranking.models.objectives import LOSSES, RankerConfig, training_labels


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "search_id": ["a", "b", "a", "b", "a", "c"],
                "item_id": ["1", "1", "2", "2", "3", "1"],
                "target": [1, 0, 3, 1, 0, 0],
            },
            index=[19, 3, 10, 4, 33, 70],
        )

    def test_contact_weights_do_not_mutate_labels(self):
        source = self.data.copy()
        for target, weight in [("binary", 1), ("ordinal", 2), ("gain", 3), ("boosted", 5)]:
            labels = training_labels(self.data, target)
            self.assertEqual(labels.tolist(), [1, 0, weight, 1, 0, 0])
            self.assertTrue(labels.index.equals(self.data.index))
        pd.testing.assert_frame_equal(self.data, source)

    def test_normalization_is_local_and_handles_no_actions(self):
        shares = training_labels(self.data, "share")
        np.testing.assert_allclose(shares, [0.25, 0, 0.75, 1, 0, 0])
        ideal = 3 + 1 / log2(3)
        normalized = training_labels(self.data, "normalized")
        np.testing.assert_allclose(normalized, [1 / ideal, 0, 3 / ideal, 1, 0, 0])

    def test_fixed_pool_and_alignment(self):
        rows = training_rows(self.data)
        self.assertEqual(rows.index.tolist(), [19, 10, 33, 3, 4])
        with self.assertRaisesRegex(ValueError, "misaligned"):
            fit_prepared(rows, rows.iloc[::-1], RankerConfig())

    def test_all_losses_can_fit_and_predict(self):
        rows = training_rows(self.data)
        features = pd.DataFrame(
            {"pctr": [0.8, 0.7, 0.5, 0.4, 0.1], "category": 1, "location_id": 2},
            index=rows.index,
        )
        for loss in LOSSES:
            with self.subTest(loss=loss):
                model = fit_prepared(rows, features, RankerConfig(loss=loss, iterations=2))
                self.assertTrue(np.isfinite(model.predict(features)).all())

    def test_invalid_configuration(self):
        for kwargs in ({"loss": "other"}, {"target": "other"}, {"iterations": 0}):
            with self.assertRaises(ValueError):
                RankerConfig(**kwargs)
