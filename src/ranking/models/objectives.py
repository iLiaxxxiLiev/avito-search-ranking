from dataclasses import dataclass

import pandas as pd
from ranking.metrics import ideal_dcg_at_10


LOSSES = {
    "yeti-ndcg": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
    "yeti-classic": "YetiRank",
    "lambdamart": "LambdaMart:metric=NDCG;top=10;type=Base;denominator=LogPosition",
    "softmax": "QuerySoftMax",
    "query-rmse": "QueryRMSE",
    "pairlogit": "PairLogit",
}
CONTACT_WEIGHTS = {"binary": 1, "ordinal": 2, "gain": 3, "boosted": 5}
TARGETS = (*CONTACT_WEIGHTS, "share", "normalized")


def training_labels(data: pd.DataFrame, target: str) -> pd.Series:
    """Encode relevance without changing the source labels or the candidate pool."""
    y = data["target"]
    if not y.isin([0, 1, 3]).all():
        raise ValueError("Expected relevance labels 0, 1 or 3")
    if target in CONTACT_WEIGHTS:
        return y.replace(3, CONTACT_WEIGHTS[target])
    if target == "share":
        denominator = y.groupby(data["search_id"], sort=False).transform("sum")
    elif target == "normalized":
        denominator = data["search_id"].map(ideal_dcg_at_10(data))
    else:
        raise ValueError(f"Unknown training target: {target!r}")
    return y / denominator.where(denominator.gt(0), 1.0)


@dataclass(frozen=True)
class RankerConfig:
    loss: str = "yeti-ndcg"
    target: str = "gain"
    iterations: int = 200
    depth: int = 6
    learning_rate: float = 0.06
    l2_leaf_reg: float | None = None
    leaf_estimation_iterations: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.loss not in LOSSES or self.target not in TARGETS:
            raise ValueError(f"Unsupported loss or target: {self.loss}, {self.target}")
        if self.iterations < 1 or self.depth < 1 or self.learning_rate <= 0:
            raise ValueError("Iterations, depth and learning rate must be positive")
        if self.l2_leaf_reg is not None and self.l2_leaf_reg < 0:
            raise ValueError("L2 regularization must be non-negative")
        if self.leaf_estimation_iterations is not None and self.leaf_estimation_iterations < 1:
            raise ValueError("Leaf estimation iterations must be positive")

    def parameters(self) -> dict:
        """Leave unspecified parameters at the loss-specific CatBoost defaults."""
        params = {
            "loss_function": LOSSES[self.loss],
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "random_seed": self.seed,
            "l2_leaf_reg": self.l2_leaf_reg,
            "leaf_estimation_iterations": self.leaf_estimation_iterations,
            "allow_writing_files": False,
            "thread_count": 8,
        }
        return {key: value for key, value in params.items() if value is not None}
