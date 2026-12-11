import unittest

import numpy as np
import pandas as pd

from ranking.holdout import FINAL_MODELS, HOLDOUT_DAY, SEEDS, evaluate, predictions
from ranking.train import temporal_split


class HoldoutTests(unittest.TestCase):
    def test_fixed_split_and_label_window(self):
        data = pd.DataFrame({"day": range(5), "search_id": list("abcde")})
        train, validation = temporal_split(data, HOLDOUT_DAY)
        self.assertEqual(train.day.tolist(), [0, 1, 2])
        self.assertEqual(validation.day.tolist(), [4])

    def test_contact_hits_count_searches_and_respect_ties(self):
        frame = pd.DataFrame({
            "search_id": ["a"] * 11 + ["b", "b", "c"],
            "item_id": [f"{i:02}" for i in range(11)] + ["x", "y", "z"],
            "target": [0] * 10 + [3, 3, 3, 0],
        })
        result = evaluate(frame, pd.Series(0.0, index=frame.index))
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["contact_searches"], 2)
        self.assertEqual(result["contact_ndcg"], 0.5)
        self.assertEqual(result["ndcg"], 0.5)

    def test_baseline_cannot_change_final_scores(self):
        frame = pd.DataFrame({"search_id": ["a", "a"], "pctr": [0.2, 0.3]})
        scores = pd.DataFrame({
            f"{name}_{seed}": [0, 1] for seed in SEEDS for name in FINAL_MODELS
        })
        self.assertEqual(scores.shape[1], 9)
        for seed in SEEDS:
            scores[f"baseline_{seed}"] = [5, 0]
        result = predictions(frame, scores)
        np.testing.assert_allclose(result["ensemble"], [-1, 1])
        np.testing.assert_allclose(result["baseline"], [1, -1])

    def test_no_contact_and_misaligned_rows(self):
        data = pd.DataFrame({"search_id": ["a", "a"], "item_id": ["x", "y"], "target": [1, 0]})
        scores = pd.Series([1, 0])
        self.assertTrue(np.isnan(evaluate(data, scores)["contact_ndcg"]))
        with self.assertRaises(ValueError):
            evaluate(data, scores.iloc[::-1])
