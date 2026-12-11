"""Read and validate the impression tables supplied by Avito."""

from pathlib import Path
from typing import Literal

import pandas as pd


RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PAIR_COLUMNS = ["search_id", "item_id"]

FEATURE_DTYPES = {
    "search_id": "string",
    "item_id": "string",
    "day": "int64",
    "pctr": "float64",
    "price": "int64",
    "item_age_days": "float64",
    "category": "int64",
    "location_id": "int64",
    "query": "string",
    "title": "string",
    "user_known": "Int64",
    "user_history_present": "Int64",
    "user_views_7d": "Int64",
    "user_item_views_7d": "Int64",
    "user_logcat_views_7d": "Int64",
    "user_item_hours_since_view": "float64",
    "user_logcat_view_share_7d": "float64",
    "user_logcat_hours_since_view": "float64",
    "user_logcat_median_view_price_7d": "float64",
    "price_vs_user_logcat_median_7d": "float64",
}


def load_impressions(
    split: Literal["train", "test"],
    data_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Load one split without changing row order or imputing missing values."""
    if split not in {"train", "test"}:
        raise ValueError(f"Unknown split: {split!r}")

    dtypes = FEATURE_DTYPES.copy()
    if split == "train":
        dtypes["target"] = "int64"

    path = data_dir / f"{split}.csv.gz"
    frame = pd.read_csv(path, dtype=dtypes, keep_default_na=False, na_values=[""])

    missing = sorted(set(dtypes) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(dtypes))

    if missing or extra:
        raise ValueError(f"{path.name}: missing columns {missing}, extra columns {extra}")

    if frame.empty:
        raise ValueError(f"{path.name}: empty dataset")

    if frame[PAIR_COLUMNS].isna().any().any():
        raise ValueError(f"{path.name}: missing search_id or item_id")

    if frame.duplicated(PAIR_COLUMNS).any():
        raise ValueError(f"{path.name}: duplicate (search_id, item_id) pairs")

    if split == "train" and not frame["target"].isin([0, 1, 3]).all():
        raise ValueError(f"{path.name}: expected target values 0, 1 or 3")

    return frame