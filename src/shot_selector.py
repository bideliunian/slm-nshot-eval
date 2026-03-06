"""
Few-shot example selection strategies.

Supports TF-IDF similarity-based selection and random selection (control condition).
"""

from __future__ import annotations

import random


def select_shots(
    query: str,
    pool: list[dict],
    k: int,
    strategy: str = "tfidf",
    seed: int = 42,
) -> list[dict]:
    """
    Select k examples from pool for use as few-shot demonstrations.

    Args:
        query: The test query (used for similarity computation in tfidf strategy)
        pool: List of {"input": str, "output": str} dicts
        k: Number of shots to select (0 returns empty list)
        strategy: "tfidf" for similarity-based, "random" for random sampling
        seed: Random seed for reproducibility (random strategy only)

    Returns:
        List of up to k shot dicts, ordered by descending relevance (tfidf)
        or shuffled (random).
    """
    if k == 0 or not pool:
        return []

    k = min(k, len(pool))

    if strategy == "random":
        rng = random.Random(seed)
        return rng.sample(pool, k)

    if strategy == "tfidf":
        return _tfidf_select(query, pool, k)

    raise ValueError(f"Unknown shot selection strategy: {strategy!r}. Use 'tfidf' or 'random'.")


def _tfidf_select(query: str, pool: list[dict], k: int) -> list[dict]:
    """Select k most TF-IDF-similar pool examples to the query."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError as e:
        raise RuntimeError("scikit-learn required for tfidf strategy. Run: uv add scikit-learn") from e

    texts = [query] + [item["input"] for item in pool]
    vectorizer = TfidfVectorizer(min_df=1, stop_words=None)

    try:
        vecs = vectorizer.fit_transform(texts)
    except ValueError:
        # Fallback to random if TF-IDF fails (e.g., all identical texts)
        return random.sample(pool, k)

    sims = cosine_similarity(vecs[0:1], vecs[1:]).flatten()
    top_indices = sims.argsort()[-k:][::-1]
    return [pool[i] for i in top_indices]
