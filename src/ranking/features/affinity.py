#Персонализация
import numpy as np
import pandas as pd

from ranking.features.text import tokenize


def affinity_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare with other candidates the buyer saw before this search."""
    seen = frame["user_item_views_7d"].fillna(0).gt(0).to_numpy(dtype=bool)
    titles = frame["title"].fillna("").to_numpy()
    prices = np.log1p(frame["price"].to_numpy())
    out = np.full((len(frame), 2), np.nan, dtype="float32")

    for indices in frame.groupby("search_id", sort=False).indices.values():
        reference = indices[seen[indices]]
        if not len(reference):
            continue
        examples = {j: tokenize(titles[j]) for j in reference}
        for i in indices:
            # Matching a seen ad to itself would always give a perfect match.
            others = reference[reference != i]
            if not len(others):
                continue
            words = tokenize(titles[i])
            similarities = (
                len(words & doc) / len(words | doc)
                for j, doc in examples.items() if i != j and doc and words
            )
            out[i, 0] = max(similarities, default=np.nan)
            out[i, 1] = np.abs(prices[i] - prices[others]).min()

    data = pd.DataFrame(out, index=frame.index, columns=["seen_title_similarity", "seen_price_gap"])
    distance = frame["price_vs_user_logcat_median_7d"].abs()
    groups = distance.groupby(frame["search_id"], sort=False)
    data["user_price_distance"] = distance.astype("float32")
    data["user_price_distance_pct"] = groups.rank(pct=True).astype("float32")
    return data
