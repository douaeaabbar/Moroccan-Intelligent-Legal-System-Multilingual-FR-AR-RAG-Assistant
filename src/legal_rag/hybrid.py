"""Hybrid search: BM25 keywords + FAISS semantic search, merged with Reciprocal Rank Fusion."""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from legal_rag.rag import semantic_search
from legal_rag.stopwords import STOPWORDS

RRF_K = 60  # standard value from the RRF paper (Cormack, Clarke & Büttcher, 2009)
CANDIDATES = 20  # how many results each method proposes before fusion

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase words (French or Arabic), without 1-letter pieces like the l in l'."""
    return [w for w in _WORD.findall(text.lower()) if len(w) > 1]


def keyword_tokens(text: str) -> list[str]:
    """Tokens used by BM25: tokenize(text) without French and Arabic stopwords."""
    return [w for w in tokenize(text) if w not in STOPWORDS]


def build_bm25(metadata: list[dict]) -> BM25Okapi:
    """BM25 index over each article's title + text, in the same order as metadata."""
    corpus = [
        keyword_tokens(f"{a.get('title', '')} {a.get('article_text', '')}")
        for a in metadata
    ]
    return BM25Okapi(corpus)


def keyword_search(
    query: str, bm25: BM25Okapi, metadata: list[dict], top_k: int
) -> list[int]:
    """Ids of the top_k articles sharing words with the query (empty if none)."""
    scores = bm25.get_scores(keyword_tokens(query))
    ranked = sorted(range(len(metadata)), key=lambda i: scores[i], reverse=True)
    return [metadata[i]["id"] for i in ranked[:top_k] if scores[i] > 0]


def rrf_scores(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Each id gets the sum of 1 / (k + position) over the rankings it appears in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return scores


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge several rankings into one, best combined position first."""
    scores = rrf_scores(rankings, k)
    return sorted(scores, key=lambda item: scores[item], reverse=True)


def hybrid_search(
    query: str,
    index: Any,
    metadata: list[dict],
    model: Any,
    top_k: int = 5,
    category_filter: str | None = None,
    *,
    bm25: BM25Okapi,
) -> list[dict]:
    """Same output as semantic_search, ranked by RRF over the FAISS and BM25 results."""
    semantic = semantic_search(
        query, index, metadata, model, top_k=CANDIDATES, category_filter=category_filter
    )
    by_id = {a["id"]: a for a in metadata}
    keyword = [
        i
        for i in keyword_search(query, bm25, metadata, top_k=CANDIDATES)
        if not category_filter or by_id[i].get("category") == category_filter
    ]
    scores = rrf_scores([[r["id"] for r in semantic], keyword])
    results = []
    for article_id in sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]:
        article = by_id[article_id].copy()
        article["score"] = scores[article_id]
        results.append(article)
    return results
