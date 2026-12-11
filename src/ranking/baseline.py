"""Evaluate the supplied pctr scores on the development validation day."""

from ranking.data import PAIR_COLUMNS, load_impressions
from ranking.metrics import expected_random_ndcg_at_10, ndcg_at_10


VALIDATION_DAY = 3


def main() -> None:
    train = load_impressions("train")
    validation = train.loc[
        train["day"].eq(VALIDATION_DAY), PAIR_COLUMNS + ["target", "pctr"]
    ].rename(columns={"pctr": "score"})
    del train

    active = validation.groupby("search_id", sort=False)["target"].max().gt(0)
    random_score = expected_random_ndcg_at_10(validation)
    pctr_score = ndcg_at_10(validation)

    print(f"Validation day: {VALIDATION_DAY}")
    print(f"Impressions: {len(validation):,}")
    print(f"Eligible searches: {active.sum():,} / {len(active):,}")
    print(f"Expected random NDCG@10: {random_score:.8f}")
    print(f"pctr NDCG@10:            {pctr_score:.8f}")
    print(f"Absolute gain:           {pctr_score - random_score:+.8f}")


if __name__ == "__main__":
    main()
