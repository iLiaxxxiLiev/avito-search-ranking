"""Train a search ranker with a reproducible choice of feature blocks."""

import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.features.search import search_features
from ranking.features.text import text_features


FEATURE_SETS = {
    "base": (),
    "relative": (search_features,),
    "text": (text_features,),
    "all": (search_features, text_features),
}
CATEGORICAL_FEATURES = ["category", "location_id"]
NUMERIC_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def build_features(frame: pd.DataFrame, feature_set: str = "base") -> pd.DataFrame:
    """Use the same feature order at training and prediction time."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set!r}")
    numeric = frame[NUMERIC_FEATURES].astype("float32")
    blocks = [numeric, frame[CATEGORICAL_FEATURES]]
    blocks.extend(builder(frame) for builder in FEATURE_SETS[feature_set])
    return pd.concat(blocks, axis=1)


def fit_ranker(train: pd.DataFrame, feature_set: str = "base") -> CatBoostRanker:
    """Keep whole searches with at least one pair of different relevance."""
    targets = train.groupby("search_id", sort=False)["target"]
    informative = targets.transform("max").ne(targets.transform("min"))
    grouped = train.loc[informative].sort_values("search_id", kind="stable")
    if grouped.empty:
        raise ValueError("No searches with different relevance labels")

    pool = Pool(
        data=build_features(grouped, feature_set),
        label=grouped["target"],
        group_id=pd.factorize(grouped["search_id"])[0],
        cat_features=CATEGORICAL_FEATURES,
    )
    model = CatBoostRanker(
        loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
        iterations=200,
        depth=6,
        learning_rate=0.06,
        random_seed=42,
        thread_count=8,
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(pool)
    return model
