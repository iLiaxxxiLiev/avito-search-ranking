import unittest

import numpy as np
import pandas as pd

from ranking.features.search import search_features
from ranking.features.text import text_features
from ranking.models.catboost_ranker import NUMERIC_FEATURES, build_features


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "search_id": ["a", "b", "a"],
                "item_id": ["one", "two", "three"],
                "location_id": [7, 7, 8],
                "category": [1, 2, 1],
                "price": [0, 0, 100],
                "pctr": [0.2, 0.9, 0.2],
                "item_age_days": [5, 2, 1],
                "query": ["Ёлка 120 ёлка", pd.NA, "Ёлка 120 ёлка"],
                "title": ["Елка, 120 см", "Прицеп", "Елка 150"],
            },
            index=[19, 3, 10],
        )

    def test_search_boundaries_ties_and_zero_prices(self):
        features = search_features(self.frame)
        self.assertEqual(features.index.tolist(), [19, 3, 10])
        self.assertEqual(features.search_size.tolist(), [2, 1, 2])
        self.assertEqual(features.pctr_rank.tolist(), [1.5, 1.0, 1.5])
        self.assertEqual(features.location_share.tolist(), [0.5, 1.0, 0.5])
        self.assertAlmostEqual(features.at[19, "log_price_gap"], -np.log1p(50), places=6)
        self.assertEqual(features.at[3, "log_price_gap"], 0)
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_text_normalization_and_missing_query(self):
        features = text_features(self.frame)
        self.assertEqual(features.at[19, "query_coverage"], 1)
        self.assertAlmostEqual(features.at[19, "token_jaccard"], 2 / 3)
        self.assertEqual(features.at[10, "query_number_coverage"], 0)
        self.assertEqual(features.at[10, "query_coverage"], 0.5)
        self.assertTrue(pd.isna(features.at[3, "query_coverage"]))

    def test_feature_sets_ignore_target_and_preserve_rows(self):
        data = self.frame.copy()
        for col in NUMERIC_FEATURES:
            if col not in data:
                data[col] = 0
        for mode, count in {"base": 15, "relative": 24, "text": 21, "all": 30}.items():
            with self.subTest(mode=mode):
                features = build_features(data, mode)
                self.assertEqual(features.shape, (3, count))
                self.assertTrue(features.columns.is_unique)
                shuffled = data.assign(target=[0, 1, 3]).iloc[::-1]
                pd.testing.assert_frame_equal(features, build_features(shuffled, mode).loc[data.index])
