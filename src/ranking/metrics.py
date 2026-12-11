"""Avito NDCG@10 with linear relevance and equal weights per active search."""

import numpy as np
import pandas as pd

from ranking.data import PAIR_COLUMNS


DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


def _candidates(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame[PAIR_COLUMNS + ["target"]].reset_index(drop=True).copy()
    data[PAIR_COLUMNS] = data[PAIR_COLUMNS].astype("string")
    if data[PAIR_COLUMNS].isna().any().any() or data[PAIR_COLUMNS].eq("").any().any():
        raise ValueError("Missing search_id or item_id")
    if data.duplicated(PAIR_COLUMNS).any():
        raise ValueError("Duplicate (search_id, item_id) pairs")
    if not data["target"].isin([0, 1, 3]).all():
        raise ValueError("Expected target values 0, 1 or 3")

    active = data.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    if not active.any():
        raise ValueError("NDCG@10 is undefined without searches with positive relevance")
    return data.loc[active]


def _dcg_at_10(data: pd.DataFrame, order: str) -> pd.Series:
    ranked = data.sort_values(
        ["search_id", order, "item_id"], ascending=[True, False, True]
    )
    position = ranked.groupby("search_id", sort=False).cumcount()
    top = position.lt(len(DISCOUNTS))
    gains = ranked.loc[top, "target"] * DISCOUNTS[position[top].to_numpy()]
    return gains.groupby(ranked.loc[top, "search_id"], sort=False).sum()


def ideal_dcg_at_10(frame: pd.DataFrame) -> pd.Series:
    """Return one ideal DCG per search in a validated, labeled table."""
    return _dcg_at_10(frame, "target")


def ndcg_at_10(frame: pd.DataFrame) -> float:
    """Evaluate one finite score per (search_id, item_id) in a labeled table."""
    scores = pd.to_numeric(frame["score"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    data = _candidates(frame)
    data["score"] = scores[data.index]
    actual = _dcg_at_10(data, "score")
    ideal = ideal_dcg_at_10(data)
    return float((actual / ideal).mean())


def expected_random_ndcg_at_10(frame: pd.DataFrame) -> float:
    """Exact mean NDCG@10 under uniform random ordering within each search."""
    data = _candidates(frame)
    groups = data.groupby("search_id", sort=False)["target"]
    lengths = groups.size().clip(upper=len(DISCOUNTS))
    # Each position has the group's mean relevance in expectation.
    expected = groups.mean() * DISCOUNTS.cumsum()[lengths.to_numpy() - 1]
    ideal = ideal_dcg_at_10(data)
    return float((expected / ideal).mean())
