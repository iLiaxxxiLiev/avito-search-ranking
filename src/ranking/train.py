import pandas as pd

from ranking.baseline import VALIDATION_DAY
from ranking.data import PAIR_COLUMNS, load_impressions
from ranking.metrics import ndcg_at_10
from ranking.models.catboost_ranker import build_features, fit_ranker


def temporal_split(
    frame: pd.DataFrame, validation_day: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave a full day for the 24-hour label window to close."""
    train = frame.loc[frame["day"] < validation_day - 1]
    validation = frame.loc[frame["day"] == validation_day]
    if train.empty or validation.empty:
        raise ValueError("Empty training or validation split")
    if train["search_id"].isin(validation["search_id"]).any():
        raise ValueError("Overlapping search IDs across splits")
    return train, validation


def main() -> None:
    train, validation = temporal_split(load_impressions("train"), VALIDATION_DAY)
    model = fit_ranker(train)
    predictions = model.predict(build_features(validation))

    candidates = validation[PAIR_COLUMNS + ["target"]]
    baseline = ndcg_at_10(candidates.assign(score=validation["pctr"]))
    score = ndcg_at_10(candidates.assign(score=predictions))
    print(f"Validation day: {VALIDATION_DAY}")
    print(f"pctr NDCG@10:           {baseline:.8f}")
    print(f"CatBoostRanker NDCG@10: {score:.8f}")
    print(f"Absolute gain:          {score - baseline:+.8f}")


if __name__ == "__main__":
    main()
