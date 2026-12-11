import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.data import PAIR_COLUMNS, RAW_DATA_DIR, load_impressions
from ranking.ensemble import blend_scores, component_scores
from ranking.holdout import FEATURE_SET, FINAL_MODELS, SEEDS
from ranking.models.catboost_ranker import build_features, training_rows


def prepare_data() -> tuple[pd.DataFrame, ...]:
    train = training_rows(load_impressions("train"))
    x_train = build_features(train, FEATURE_SET)
    labels = train[PAIR_COLUMNS + ["target"]]
    del train
    test = load_impressions("test")
    if test["search_id"].isin(labels["search_id"]).any():
        raise ValueError("Overlapping train and test searches")
    x_test = build_features(test, FEATURE_SET)
    return labels, x_train, test[PAIR_COLUMNS], x_test


def make_submission(
    template: pd.DataFrame, keys: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    """Validate the fixed ensemble and restore the exact template order."""
    columns = [f"{model}_{seed}" for seed in SEEDS for model in FINAL_MODELS]
    if not scores.columns.is_unique or set(scores.columns) != set(columns):
        raise ValueError("Expected exactly the nine final model predictions")
    for frame in (template, keys):
        pairs = frame[PAIR_COLUMNS]
        if pairs.empty or pairs.isna().any().any() or pairs.eq("").any().any():
            raise ValueError("Empty or missing candidate IDs")
        if pairs.duplicated().any():
            raise ValueError("Duplicate candidate pairs")
    if len(template) != len(keys):
        raise ValueError("Candidate count differs from template")

    blended = blend_scores(scores[columns], keys["search_id"], method="standard")
    output = template[PAIR_COLUMNS].merge(
        keys[PAIR_COLUMNS].assign(score=blended),
        on=PAIR_COLUMNS,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if not np.isfinite(output["score"]).all():
        raise ValueError("Missing candidate or non-finite score")
    return output


def save_submission(keys: pd.DataFrame, scores: pd.DataFrame, output: Path) -> None:
    template = pd.read_csv(
        RAW_DATA_DIR / "sample_submission.csv",
        dtype={name: "string" for name in PAIR_COLUMNS},
        keep_default_na=False,
    )
    submission = make_submission(template, keys, scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False, mode="x")
    print(f"Saved {len(submission):,} predictions to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    labels, x_train, keys, x_test = prepare_data()
    scores = component_scores(labels, x_train, x_test, SEEDS, models=FINAL_MODELS)
    save_submission(keys, scores, args.output)


if __name__ == "__main__":
    main()
