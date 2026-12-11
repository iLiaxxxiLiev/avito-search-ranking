import unittest
from itertools import permutations
from math import log2

import pandas as pd

from ranking.metrics import expected_random_ndcg_at_10, ndcg_at_10


def examples(*rows):
    return pd.DataFrame(rows, columns=["search_id", "item_id", "target", "score"])


class RankingMetricTests(unittest.TestCase):
    def test_linear_gain_for_contact(self):
        frame = examples(("a", "x", 1, 0.9), ("a", "y", 3, 0.2))
        discount = 1 / log2(3)
        expected = (1 + 3 * discount) / (3 + discount)
        self.assertAlmostEqual(ndcg_at_10(frame), expected)

    def test_ties_use_lexicographic_item_id(self):
        frame = examples(("a", "2", 0, 0.5), ("a", "10", 1, 0.5))
        self.assertEqual(ndcg_at_10(frame), 1.0)

    def test_only_first_ten_positions_count(self):
        frame = examples(*[("a", str(i), 0, -float(i)) for i in range(1, 12)])
        frame.loc[10, "target"] = 3
        self.assertEqual(ndcg_at_10(frame), 0.0)
        frame.loc[10, "score"] = -9.5
        self.assertAlmostEqual(ndcg_at_10(frame), 1 / log2(11))
        expected = sum(1 / log2(i + 1) for i in range(1, 11)) / 11
        self.assertAlmostEqual(expected_random_ndcg_at_10(frame), expected)

    def test_active_searches_have_equal_weight(self):
        frame = examples(
            ("a", "1", 1, 0.1),
            ("b", "1", 0, 0.7),
            ("c", "4", 0, 1.0),
            ("b", "2", 3, 0.5),
            ("a", "2", 1, 0.2),
            ("b", "3", 0, 0.1),
        )
        frame.index = [4, 2, 4, 7, 9, 0]
        self.assertAlmostEqual(ndcg_at_10(frame), (1 + 1 / log2(3)) / 2)

    def test_no_active_searches(self):
        frame = examples(("a", "1", 0, 0.4))
        with self.assertRaises(ValueError):
            ndcg_at_10(frame)

    def test_rejects_nonfinite_scores_even_in_inactive_searches(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ndcg_at_10(examples(("a", "1", 1, 1), ("b", "1", 0, value)))

    def test_rejects_invalid_candidates(self):
        for row in [("a", "x", 0, 0), ("b", "", 0, 0), ("c", "z", 2, 1)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                ndcg_at_10(examples(("a", "x", 3, 1), row))

    def test_random_expectation_matches_all_permutations(self):
        frame = examples(("a", "x", 0, 1), ("a", "y", 1, 2), ("a", "z", 3, 3))
        values = [ndcg_at_10(frame.assign(score=p)) for p in permutations([1, 2, 3])]
        self.assertAlmostEqual(expected_random_ndcg_at_10(frame), sum(values) / len(values))


if __name__ == "__main__":
    unittest.main()
