import unittest
from math import log

import numpy as np
import pandas as pd

from ranking.features.affinity import affinity_features
from ranking.features.context import gram_context_features, word_context_features
from ranking.features.relevance import relevance_features
from ranking.models.catboost_ranker import NUMERIC_FEATURES, build_features
from ranking.train import temporal_split


class RelevanceTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "search_id": ["a", "b", "a", "a"],
                "item_id": ["i", "j", "k", "l"],
                "query": ["чехол S23", pd.NA, "чехол S23", "чехол S23"],
                "title": ["Чехол S 23", pd.NA, "Чехол S23", "Чехол S22"],
                "price": [50, 0, 100, 250],
                "user_item_views_7d": [0, 1, 2, 0],
                "price_vs_user_logcat_median_7d": [-0.5, np.nan, 0, 0.5],
                "category": [1, 1, 1, 1],
                "location_id": [2, 2, 2, 2],
            },
            index=[19, 7, 4, 33],
        )
        for name in NUMERIC_FEATURES:
            if name not in self.data:
                self.data[name] = 0

    def test_phrase_and_model_number(self):
        features = relevance_features(self.data)
        self.assertEqual(features.at[19, "trigram_dice"], 1)
        self.assertEqual(features.at[19, "word_pair_coverage"], 1)
        self.assertEqual(features.at[33, "model_number_coverage"], 0)
        self.assertTrue(pd.isna(features.at[7, "trigram_dice"]))

    def test_local_weights_count_titles_not_occurrences(self):
        data = self.data.copy()
        data.loc[33, "title"] = "чехол чехол"
        features = word_context_features(data)
        common = log(4 / 3.5)
        rare = log(4 / 1.5)
        self.assertAlmostEqual(features.at[4, "local_idf_match"], common + rare)
        self.assertAlmostEqual(features.at[19, "local_idf_match"], common)
        self.assertAlmostEqual(features.at[33, "local_idf_rank"], 0.5)

    def test_other_searches_do_not_affect_scores(self):
        subset = self.data.loc[self.data.search_id == "a"]
        for builder in (word_context_features, gram_context_features, affinity_features):
            with self.subTest(builder=builder.__name__):
                pd.testing.assert_frame_equal(builder(self.data).loc[subset.index], builder(subset))

    def test_seen_candidates_exclude_self(self):
        features = affinity_features(self.data)
        self.assertTrue(pd.isna(features.at[4, "seen_title_similarity"]))
        self.assertTrue(pd.isna(features.at[7, "seen_price_gap"]))
        self.assertAlmostEqual(features.at[19, "seen_price_gap"], log(101 / 51))
        self.assertAlmostEqual(features.at[33, "seen_title_similarity"], 1 / 3)

    def test_sets_preserve_order_and_ignore_labels(self):
        sizes = {
            "context": 38,
            "enriched": 57,
            "enriched-no-history": 47,
            "enriched-no-recency": 55,
            "personalized": 61,
        }
        shuffled = self.data.iloc[::-1].assign(target=[0, 1, 0, 3])
        for mode, count in sizes.items():
            with self.subTest(mode=mode):
                features = build_features(self.data, mode)
                self.assertEqual(features.shape, (4, count))
                self.assertTrue(features.columns.is_unique)
                self.assertFalse(np.isinf(features.to_numpy()).any())
                reordered = build_features(shuffled, mode).loc[self.data.index]
                pd.testing.assert_frame_equal(features, reordered, check_exact=True)

    def test_history_ablation(self):
        data = self.data.drop(columns=self.data.filter(regex="user_").columns)
        features = build_features(data, "enriched-no-history")
        self.assertTrue(features.filter(regex="user_").empty)
        stable = build_features(self.data, "enriched-no-recency")
        self.assertTrue(stable.filter(regex="hours_since_view").empty)

    def test_temporal_gap_and_no_overlap(self):
        data = pd.DataFrame({"day": range(5), "search_id": list("abcde")})
        for day in (2, 3):
            train, valid = temporal_split(data, day)
            self.assertEqual(train.day.tolist(), list(range(day - 1)))
            self.assertEqual(valid.day.tolist(), [day])
        with self.assertRaises(ValueError):
            temporal_split(data.assign(search_id=list("abcad")), 3)
