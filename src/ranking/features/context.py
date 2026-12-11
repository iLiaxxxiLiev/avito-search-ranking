#Локальный IDF и контекст выдачи

from collections import Counter
from math import log, sqrt

import numpy as np
import pandas as pd

from ranking.features.relevance import parse_text
from ranking.features.text import tokenize


_WORD_COLUMNS = [
    "local_idf_coverage", "local_idf_match", "shared_token_count", "title_consensus",
    "extra_consensus", "unique_title_terms", "duplicate_title_count",
]
_GRAM_COLUMNS = [
    "gram_idf", "gram_idf_share", "gram_weight", "gram_consensus",
    "title_gram_coverage", "unusual_gram_share",
]


def _idf(query: frozenset[str], counts: Counter[str], size: int) -> dict[str, float]:
    # Sorting fixes summation order across Python hash seeds.
    return {term: log((size + 1) / (counts[term] + 0.5)) for term in sorted(query)}


def _context(frame: pd.DataFrame, *, characters: bool) -> pd.DataFrame:
    columns = _GRAM_COLUMNS if characters else _WORD_COLUMNS
    queries = frame["query"].fillna("").to_numpy()
    titles = frame["title"].fillna("").to_numpy()
    result = np.empty((len(frame), len(columns)), dtype="float32")

    def terms(text: str) -> frozenset[str]:
        return parse_text(text).grams if characters else tokenize(text)

    for indices in frame.groupby("search_id", sort=False).indices.values():
        docs = [terms(titles[i]) for i in indices]
        counts = Counter(term for doc in docs for term in doc)
        duplicates = Counter(docs)
        size = len(docs)
        weights = {q: _idf(terms(q), counts, size) for q in set(queries[indices])}

        for i, doc in zip(indices, docs, strict=True):
            query_weights = weights[queries[i]]
            total = sum(query_weights.values())
            hit = sum(w for term, w in query_weights.items() if term in doc)
            coverage = hit / total if total else np.nan
            # Exclude the current title's own occurrence of each term.
            shared = sum(counts[term] - 1 for term in doc)
            consensus = shared / max((size - 1) * len(doc), 1)
            unique = sum(counts[term] == 1 for term in doc)
            if characters:
                result[i] = (
                    hit, coverage, hit / sqrt(len(doc) + 1), consensus,
                    len(doc & query_weights.keys()) / len(doc) if doc else np.nan,
                    unique / len(doc) if doc else np.nan,
                )
            else:
                extra = doc - query_weights.keys()
                other = sum(counts[term] - 1 for term in extra)
                result[i] = (
                    coverage, hit, shared / max(size - 1, 1), consensus,
                    other / max((size - 1) * len(extra), 1), unique, duplicates[doc],
                )

    return pd.DataFrame(result, index=frame.index, columns=columns)


def word_context_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Weight exact query tokens using only the current search pool."""
    data = _context(frame, characters=False)
    scores = data["local_idf_match"].groupby(frame["search_id"], sort=False)
    data["local_idf_rank"] = scores.rank(pct=True).astype("float32")
    return data


def gram_context_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Weight character trigrams and compare length-adjusted scores."""
    data = _context(frame, characters=True)
    groups = data.groupby(frame["search_id"], sort=False)
    for name in ("gram_idf", "gram_weight"):
        data[name + "_pct"] = groups[name].rank(pct=True).astype("float32")
    return data
