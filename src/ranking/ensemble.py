import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from ranking.metrics import ndcg_at_10
from ranking.models.catboost_ranker import fit_prepared
from ranking.models.objectives import RankerConfig
from ranking.models.presets import CLASSIC, QUERY_RMSE, SOFTMAX
from ranking.train import prepare_split


RECIPES = {
    "baseline": RankerConfig(),
    "classic": CLASSIC,
    "softmax": SOFTMAX,
    "query-rmse": QUERY_RMSE,
}


def blend_scores(
    scores: pd.DataFrame, search_ids: pd.Series, method: str = "standard"
) -> pd.Series:
    """Give each model equal weight after scaling within each candidate list."""
    if scores.empty or not scores.index.equals(search_ids.index):
        raise ValueError("Expected aligned, non-empty predictions and search IDs")
    if search_ids.isna().any() or not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("Missing search ID or non-finite score")
    if not scores.columns.is_unique:
        raise ValueError("Model names must be unique")

    groups = scores.groupby(search_ids, sort=False)
    if method == "standard":
        # A constant prediction provides no ordering signal in this search.
        scale = groups.transform("std", ddof=0).replace(0, 1)
        normalized = (scores - groups.transform("mean")) / scale
    elif method == "rank":
        normalized = groups.rank(method="average", pct=True)
    else:
        raise ValueError(f"Unknown blending method: {method!r}")
    return normalized.mean(axis=1)


def component_scores(
    labels: pd.DataFrame,
    x_train: pd.DataFrame,
    x_predict: pd.DataFrame,
    seeds: tuple[int, ...],
    *,
    models: tuple[str, ...] = ("classic", "softmax"),
) -> pd.DataFrame:
    """Reuse the feature matrices and keep only each model's predictions."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one seed without duplicates")
    if not models or len(set(models)) != len(models) or not set(models) <= RECIPES.keys():
        raise ValueError("Provide unique, known model names")
    columns = {}
    for seed in seeds:
        for name in models:
            print(f"Training {name}, seed={seed}", flush=True)
            model = fit_prepared(labels, x_train, replace(RECIPES[name], seed=seed))
            columns[f"{name}_{seed}"] = model.predict(x_predict)
    return pd.DataFrame(columns, index=x_predict.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-day", type=int, choices=(2, 3), default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--models", nargs="+", choices=RECIPES, default=["classic", "softmax"])
    args = parser.parse_args()
    labels, x_train, candidates, x_valid = prepare_split("enriched", args.validation_day)
    scores = component_scores(
        labels, x_train, x_valid, tuple(args.seeds), models=tuple(args.models)
    )
    print(f"Validation day: {args.validation_day}")
    for name in scores:
        score = ndcg_at_10(candidates.assign(score=scores[name]))
        print(f"{name} NDCG@10: {score:.8f}")
    for method in ("standard", "rank"):
        blended = blend_scores(scores, candidates["search_id"], method)
        score = ndcg_at_10(candidates.assign(score=blended))
        print(f"Ensemble ({method}) NDCG@10: {score:.8f}")


if __name__ == "__main__":
    main()
