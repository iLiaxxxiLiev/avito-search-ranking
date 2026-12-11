from dataclasses import replace

from ranking.models.objectives import LOSSES, TARGETS, RankerConfig


CLASSIC = RankerConfig(loss="yeti-classic", iterations=350, l2_leaf_reg=0)
SOFTMAX = RankerConfig(
    loss="softmax",
    iterations=350,
    learning_rate=0.08,
    l2_leaf_reg=3,
    leaf_estimation_iterations=10,
)
QUERY_RMSE = RankerConfig(
    loss="query-rmse", depth=5, iterations=500, learning_rate=0.08, l2_leaf_reg=10
)


def benchmark_configs(suite: str, seed: int) -> dict[str, RankerConfig]:
    """Change one comparison axis at a time in the first two suites."""
    if suite == "losses":
        return {loss: RankerConfig(loss=loss, seed=seed) for loss in LOSSES}
    if suite == "targets":
        return {
            target: RankerConfig(loss="query-rmse", target=target, seed=seed)
            for target in TARGETS
        }
    if suite != "tuning":
        raise ValueError(f"Unknown benchmark suite: {suite!r}")
    recipes = {
        "classic": CLASSIC,
        "classic-shallow": replace(CLASSIC, depth=5, learning_rate=0.08, l2_leaf_reg=1),
        "softmax": SOFTMAX,
        "softmax-shallow": replace(SOFTMAX, depth=4, learning_rate=0.10),
        "query-rmse": QUERY_RMSE,
        "yeti-ndcg-shallow": replace(
            CLASSIC, loss="yeti-ndcg", depth=5, learning_rate=0.08, l2_leaf_reg=1
        ),
    }
    return {name: replace(config, seed=seed) for name, config in recipes.items()}
