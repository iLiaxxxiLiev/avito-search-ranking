import unittest

import numpy as np
import pandas as pd

from ranking.submission import FINAL_MODELS, SEEDS, make_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.keys = pd.DataFrame(
            {"search_id": ["01", "02", "01"], "item_id": ["02", "02", "10"]},
            index=[19, 3, 10],
        )
        self.template = self.keys.iloc[::-1].reset_index(drop=True).assign(score=0)
        self.scores = pd.DataFrame(
            {f"{name}_{seed}": [3.0, 7.0, 1.0] for seed in SEEDS for name in FINAL_MODELS},
            index=self.keys.index,
        )

    def test_exact_template_order_and_singleton(self):
        result = make_submission(self.template, self.keys, self.scores.iloc[:, ::-1])
        pd.testing.assert_frame_equal(result, self.template.assign(score=[-1.0, 0.0, 1.0]))

    def test_rejects_missing_extra_and_duplicate_pairs(self):
        for frame in (
            self.template.iloc[:-1],
            self.template.assign(item_id=["x", "02", "02"]),
            self.template.iloc[[0, 0, 1]],
            self.template.assign(search_id=["01", "", "01"]),
        ):
            with self.assertRaises(ValueError):
                make_submission(frame, self.keys, self.scores)

    def test_rejects_invalid_components(self):
        for frame in (
            self.scores.iloc[:, :-1],
            self.scores.assign(baseline_42=0),
            self.scores.assign(classic_42=np.inf),
            self.scores.iloc[::-1],
        ):
            with self.assertRaises(ValueError):
                make_submission(self.template, self.keys, frame)
