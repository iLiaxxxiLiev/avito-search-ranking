"""Lexical matching of search queries and ad titles."""

import re
from functools import lru_cache

import pandas as pd


TOKEN = re.compile(r"[^\W_]+")


@lru_cache(maxsize=16384)
def _tokens(text: str) -> frozenset[str]:
    return frozenset(TOKEN.findall(text.casefold().replace("ё", "е")))


def _match(query: str, title: str) -> tuple[float, ...]:
    q, t = _tokens(query), _tokens(title)
    common = len(q & t)
    numbers = {word for word in q if word.isdigit()}
    prefixes = {word[:4] for word in t}
    return (
        len(q),
        len(t),
        common / len(q) if q else float("nan"),
        common / len(q | t) if q and t else float("nan"),
        sum(word[:4] in prefixes for word in q) / len(q) if q else float("nan"),
        len(numbers & t) / len(numbers) if numbers else float("nan"),
    )


def text_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare unique tokens without fitting a vocabulary on validation data."""
    queries = frame["query"].fillna("")
    titles = frame["title"].fillna("")
    return pd.DataFrame(
        (_match(q, t) for q, t in zip(queries, titles, strict=True)),
        index=frame.index,
        columns=[
            "query_token_count",
            "title_token_count",
            "query_coverage",
            "token_jaccard",
            "query_prefix_coverage",
            "query_number_coverage",
        ],
        dtype="float32",
    )
