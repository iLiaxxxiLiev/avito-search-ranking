import pandas as pd

from ranking.ensemble import blend_scores, component_scores
from ranking.metrics import ndcg_at_10
from ranking.train import prepare_split


HOLDOUT_DAY = 4
FEATURE_SET = "enriched"
SEEDS = (42, 17, 73)
FINAL_MODELS = ("classic", "softmax", "query-rmse")


def evaluate(candidates: pd.DataFrame, scores: pd.Series) -> dict[str, float | int]:
    """Evaluate every active search and report the contact subset separately."""
    if not scores.index.equals(candidates.index):
        raise ValueError("Scores must be aligned with the candidate rows")
    data = candidates.assign(score=scores)
    overall = ndcg_at_10(data)
    contact_ids = data.loc[data["target"].eq(3), "search_id"].unique()
    contacts = data.loc[data["search_id"].isin(contact_ids)]
    ranked = contacts.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    top = ranked.groupby("search_id", sort=False).head(10)
    hits = top.loc[top["target"].eq(3), "search_id"].nunique()
    return {
        "ndcg": overall,
        "contact_ndcg": ndcg_at_10(contacts) if len(contact_ids) else float("nan"),
        "hits": hits,
        "contact_searches": len(contact_ids),
    }


def predictions(candidates: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Separate the three reference models from the nine fixed ensemble members."""
    search_ids = candidates["search_id"]
    reference = [f"baseline_{seed}" for seed in SEEDS]
    final = [f"{name}_{seed}" for seed in SEEDS for name in FINAL_MODELS]
    return pd.DataFrame({
        "pctr": candidates["pctr"],
        "baseline": blend_scores(scores[reference], search_ids),
        "ensemble": blend_scores(scores[final], search_ids),
    })


def report(candidates: pd.DataFrame, scores: pd.DataFrame) -> None:
    active = candidates.groupby("search_id", sort=False)["target"].max().gt(0)
    print(f"Holdout day: {HOLDOUT_DAY}, impressions: {len(candidates):,}")
    print(f"Active searches: {active.sum():,} / {len(active):,}")
    results = {}
    for name, values in predictions(candidates, scores).items():
        result = evaluate(candidates, values)
        results[name] = result["ndcg"]
        print(
            f"{name}: NDCG@10={result['ndcg']:.8f}, "
            f"contact NDCG@10={result['contact_ndcg']:.8f}, "
            f"contact hits@10={result['hits']}/{result['contact_searches']}"
        )
    for reference in ("pctr", "baseline"):
        print(f"Gain over {reference}: {results['ensemble'] - results[reference]:+.8f}")


def main() -> None:
    labels, x_train, candidates, x_valid = prepare_split(FEATURE_SET, HOLDOUT_DAY)
    scores = component_scores(
        labels, x_train, x_valid, SEEDS, models=("baseline", *FINAL_MODELS)
    )
    report(candidates, scores)


if __name__ == "__main__":
    main()
