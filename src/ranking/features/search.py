import numpy as np
import pandas as pd


def search_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute features on complete searches, preserving the original row order."""
    groups = frame.groupby("search_id", sort=False)
    size = groups["item_id"].transform("size")
    local_count = frame.groupby(
        ["search_id", "location_id"], sort=False
    )["item_id"].transform("size")
    median_price = groups["price"].transform("median")
    price_gap = np.log1p(frame["price"]) - np.log1p(median_price)

    return pd.DataFrame(
        {
            "search_size": size,
            "location_share": local_count / size,
            "price_percentile": groups["price"].rank(pct=True),
            "log_price_gap": price_gap,
            "abs_log_price_gap": price_gap.abs(),
            "age_percentile": groups["item_age_days"].rank(pct=True),
            "pctr_rank": groups["pctr"].rank(ascending=False),
            "pctr_to_best": groups["pctr"].transform("max") - frame["pctr"],
            "pctr_to_median": frame["pctr"] - groups["pctr"].transform("median"),
        },
        index=frame.index,
        dtype="float32",
    )
