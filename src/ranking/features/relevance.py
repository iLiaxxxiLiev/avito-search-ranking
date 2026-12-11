#Расширенное сопоставление текстов
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd


_PART = re.compile(r"[^\W\d_]+|\d+")


@dataclass(frozen=True, slots=True)
class ParsedText:
    parts: tuple[str, ...]
    compact: str
    grams: frozenset[str]
    numbers: frozenset[str]


@lru_cache(maxsize=16384)
def parse_text(text: str) -> ParsedText:
    """Split letters from digits so 's23' and 'S 23' are comparable."""
    clean = text.casefold().replace("ё", "е").replace("[скрыто]", " ")
    parts = tuple(_PART.findall(clean))
    compact = "".join(parts)
    grams = frozenset(compact[i : i + 3] for i in range(len(compact) - 2))
    numbers = frozenset(word for word in parts if word.isdigit())
    return ParsedText(parts, compact, grams, numbers)


def _match(query: ParsedText, title: ParsedText) -> tuple[float, ...]:
    common = len(query.grams & title.grams)
    shared = set(query.parts) & set(title.parts)
    position = next((i for i, word in enumerate(title.parts) if word in shared), np.nan)
    pairs = set(zip(query.parts, query.parts[1:]))
    matched_pairs = pairs.intersection(zip(title.parts, title.parts[1:]))
    length = len(title.compact)
    return (
        length,
        length / len(query.compact) if query.compact else np.nan,
        common / len(query.grams) if query.grams else np.nan,
        2 * common / (len(query.grams) + len(title.grams))
        if query.grams and title.grams else np.nan,
        float(query.compact in title.compact) if query.compact else np.nan,
        float(title.compact.startswith(query.compact)) if query.compact else np.nan,
        position,
        len(matched_pairs) / len(pairs) if pairs else np.nan,
        len(query.numbers & title.numbers) / len(query.numbers) if query.numbers else np.nan,
        len(title.numbers - query.numbers),
        len(shared) / len(set(title.parts)) if title.parts else np.nan,
    )


def relevance_features(frame: pd.DataFrame) -> pd.DataFrame:
    queries = frame["query"].fillna("")
    titles = frame["title"].fillna("")
    rows = (_match(parse_text(q), parse_text(t)) for q, t in zip(queries, titles, strict=True))
    return pd.DataFrame(
        rows,
        index=frame.index,
        columns=[
            "title_chars",
            "title_query_length_ratio",
            "trigram_coverage",
            "trigram_dice",
            "contains_query",
            "starts_with_query",
            "first_match_position",
            "word_pair_coverage",
            "model_number_coverage",
            "extra_number_count",
            "title_coverage",
        ],
        dtype="float32",
    )
