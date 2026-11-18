"""Tests for src/legal_rag/hybrid.py (SPEC-hybrid AC1-AC4). No model download needed."""

import pickle
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from legal_rag import hybrid

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def metadata():
    with open(ROOT / "vector_db" / "metadata.pkl", "rb") as f:
        return pickle.load(f)


# AC1 — tokenizer: lowercase words, drops 1-letter pieces, keeps Arabic
def test_tokenize_french_and_arabic():
    assert hybrid.tokenize("L'arbitrage, au Maroc !") == ["arbitrage", "au", "maroc"]
    assert hybrid.tokenize("محاكمة عادلة") == ["محاكمة", "عادلة"]


# AC2 — Reciprocal Rank Fusion: appearing high in both lists wins
def test_rrf_fuse_orders_by_combined_rank():
    assert hybrid.rrf_fuse([[1, 2, 3], [3, 1]], k=60) == [1, 3, 2]


# AC3 — BM25 keyword search on the 45 real articles
def test_keyword_search_finds_minimum_wage_article(metadata):
    bm25 = hybrid.build_bm25(metadata)
    assert hybrid.keyword_search("salaire minimum", bm25, metadata, top_k=5)[0] == 13


def test_keyword_search_empty_when_no_shared_word(metadata):
    bm25 = hybrid.build_bm25(metadata)
    assert hybrid.keyword_search("xyzzy qwerty", bm25, metadata, top_k=5) == []


# AC4 — hybrid search: same format as semantic_search, filter + limit respected
class FakeEmbedder:
    """Always returns the vector of the first stored article."""

    def __init__(self, vector):
        self.vector = vector

    def encode(self, texts, normalize_embeddings=True):
        return np.array([self.vector], dtype=np.float32)


def test_hybrid_search_respects_filter_limit_and_format(metadata):
    import faiss

    index = faiss.read_index(str(ROOT / "vector_db" / "faiss_index.bin"))
    embeddings = np.load(ROOT / "vector_db" / "embeddings.npy")
    bm25 = hybrid.build_bm25(metadata)

    results = hybrid.hybrid_search(
        "salaire minimum employeur",
        index,
        metadata,
        FakeEmbedder(embeddings[0]),
        top_k=3,
        category_filter="social",
        bm25=bm25,
    )

    assert 0 < len(results) <= 3
    assert all(r["category"] == "social" for r in results)
    ids = [r["id"] for r in results]
    assert len(ids) == len(set(ids))
    assert all("score" in r for r in results)


# AC5 — the evaluation runs end to end with hybrid search
def test_evaluate_with_hybrid_search(metadata):
    import faiss

    from legal_rag.evaluation import evaluate

    index = faiss.read_index(str(ROOT / "vector_db" / "faiss_index.bin"))
    embeddings = np.load(ROOT / "vector_db" / "embeddings.npy")
    search = partial(hybrid.hybrid_search, bm25=hybrid.build_bm25(metadata))
    queries = [
        {
            "question": "salaire minimum",
            "lang": "fr",
            "category": "social",
            "expected_ids": {13},
        },
        {
            "question": "محاكمة عادلة",
            "lang": "ar",
            "category": "penal",
            "expected_ids": {44},
        },
    ]

    report = evaluate(
        queries, index, metadata, FakeEmbedder(embeddings[0]), search=search
    )

    assert report["overall"]["n"] == 2
    assert report["fr"]["recall@1"] == 1.0  # BM25 alone finds article 13


# AC8 — BM25 ignores French and Arabic stopwords
def test_keyword_tokens_remove_stopwords():
    assert hybrid.keyword_tokens("de la sanction et un vol") == ["sanction", "vol"]
    assert hybrid.keyword_tokens("عقوبة السرقة في") == ["عقوبة", "السرقة"]


def test_keyword_search_empty_when_query_has_only_stopwords(metadata):
    bm25 = hybrid.build_bm25(metadata)
    assert hybrid.keyword_search("de la et un", bm25, metadata, top_k=5) == []
