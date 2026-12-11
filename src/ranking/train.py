import argparse

import pandas as pd

from ranking.baseline import VALIDATION_DAY
from ranking.data import PAIR_COLUMNS, load_impressions
from ranking.metrics import ndcg_at_10
from ranking.models.catboost_ranker import FEATURE_SETS, build_features, fit_prepared, training_rows
from ranking.models.objectives import LOSSES, TARGETS, RankerConfig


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


def prepare_split(feature_set: str, day: int) -> tuple[pd.DataFrame, ...]:
    """Build both feature matrices once for a series of comparable runs."""
    train, validation = temporal_split(load_impressions("train"), day)
    grouped = training_rows(train)
    del train
    x_train = build_features(grouped, feature_set)
    x_valid = build_features(validation, feature_set)
    labels = grouped[PAIR_COLUMNS + ["target"]]
    candidates = validation[PAIR_COLUMNS + ["target", "pctr"]]
    return labels, x_train, candidates, x_valid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", choices=FEATURE_SETS, default="base")
    parser.add_argument("--validation-day", type=int, choices=(2, 3), default=VALIDATION_DAY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=LOSSES, default="yeti-ndcg")
    parser.add_argument("--target", choices=TARGETS, default="gain")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--l2-leaf-reg", type=float)
    parser.add_argument("--leaf-estimation-iterations", type=int)
    args = parser.parse_args()
    config = RankerConfig(
        loss=args.loss,
        target=args.target,
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=args.l2_leaf_reg,
        leaf_estimation_iterations=args.leaf_estimation_iterations,
        seed=args.seed,
    )
    labels, x_train, candidates, x_valid = prepare_split(args.features, args.validation_day)
    model = fit_prepared(labels, x_train, config, verbose=50)
    predictions = model.predict(x_valid)
    baseline = ndcg_at_10(candidates.assign(score=candidates["pctr"]))
    score = ndcg_at_10(candidates.assign(score=predictions))
    print(f"Feature set: {args.features} ({x_valid.shape[1]} features)")
    print(f"Validation day: {args.validation_day}, seed: {args.seed}")
    print(f"Loss: {args.loss}, training target: {args.target}")
    print(f"pctr NDCG@10:           {baseline:.8f}")
    print(f"CatBoostRanker NDCG@10: {score:.8f}")
    print(f"Absolute gain:          {score - baseline:+.8f}")


if __name__ == "__main__":
    main()
