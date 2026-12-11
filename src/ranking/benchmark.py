import argparse

from ranking.metrics import ndcg_at_10
from ranking.models.catboost_ranker import fit_prepared
from ranking.models.presets import benchmark_configs
from ranking.train import prepare_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("losses", "targets", "tuning"), required=True)
    parser.add_argument("--validation-day", type=int, choices=(2, 3), default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    configs = benchmark_configs(args.suite, args.seed)
    labels, x_train, candidates, x_valid = prepare_split("enriched", args.validation_day)
    print("day,seed,suite,model,trees,ndcg_at_10")
    for name, config in configs.items():
        model = fit_prepared(labels, x_train, config)
        checkpoints = [config.iterations]
        if args.suite == "tuning":
            checkpoints = [n for n in (100, 200, 350, 500) if n <= config.iterations]
        for trees in checkpoints:
            predictions = model.predict(x_valid, ntree_end=trees)
            score = ndcg_at_10(candidates.assign(score=predictions))
            print(
                f"{args.validation_day},{args.seed},{args.suite},{name},{trees},{score:.8f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
