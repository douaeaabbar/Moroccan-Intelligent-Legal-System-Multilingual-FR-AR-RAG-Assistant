# SPEC — Step 3: Hybrid search (BM25 + FAISS, RRF fusion)

Goal: add keyword search (BM25) next to semantic search (FAISS), merge both rankings with
Reciprocal Rank Fusion, and keep it in the app only if it beats the baseline.

## Requirements (source)
- R1 `src/legal_rag/hybrid.py`: tokenizer, BM25 index over title + article text,
  `keyword_search`, `rrf_fuse`, `hybrid_search` (CLAUDE.md: "recherche hybride"; option A chosen).
- R2 `hybrid_search` returns the same format as `semantic_search` (list of article dicts with
  `score`, `top_k`, `category_filter`, no duplicates) and reuses `semantic_search` for the FAISS side.
- R3 `evaluate()` accepts the search function; `scripts/evaluate.py --method hybrid` writes
  `eval/results/hybrid.json` (SPEC-evaluation; compare with `eval/results/baseline.json`).
- R4 `rank-bm25` added to `requirements.txt`; tests need no model download; `pytest`/`ruff` green.
- R5 Decision rule, fixed before measuring: the app uses hybrid search only if overall Recall@1
  > 0.765 AND overall MRR >= 0.829 AND Arabic Recall@1 >= 0.667 (baseline values).
- R6 One corrective attempt: BM25 ignores the NLTK French + Arabic stopwords, copied unchanged
  into `src/legal_rag/stopwords.py` (no word chosen from our questions). Result written to
  `eval/results/hybrid_stopwords.json`. The R5 rule does not change.

## Acceptance criteria
- AC1 Given "L'arbitrage, au Maroc !", When tokenized, Then ["arbitrage", "au", "maroc"];
  Given "محاكمة عادلة", Then ["محاكمة", "عادلة"].
- AC2 Given rankings [1, 2, 3] and [3, 1], When fused with RRF (k=60), Then the order is [1, 3, 2].
- AC3 Given the 45 articles, When `keyword_search("salaire minimum")` runs, Then article 13 is first;
  Given a query sharing no word with any article, Then the result is empty.
- AC4 Given the real index and a fake embedder, When `hybrid_search` runs with `top_k=3` and a
  category filter, Then at most 3 unique articles of that category are returned, each with a `score`.
- AC5 Given `evaluate(..., search=hybrid)`, Then it returns the same report structure as before;
  When `python scripts/evaluate.py --method hybrid` runs, Then `eval/results/hybrid.json` is written.
- AC6 Given both reports, Then the R5 rule decides whether the app switches; decision recorded
  in `docs/decisions/003-hybrid-search.md` with the before/after table.
- AC7 Given the repo, When `pytest -q`, `ruff check .`, `ruff format --check .` run, Then all pass.
- AC8 Given "de la sanction et un vol", When `keyword_tokens` runs, Then ["sanction", "vol"];
  Given "عقوبة السرقة في", Then ["عقوبة", "السرقة"].

## Out of scope
- Reranker, query translation (AR → FR), stemming, editing the stopword lists, new articles.
- Any further fix if R6 fails R5: the app stays on semantic search.
- Tuning RRF k or weights on the evaluation set (34 questions: risk of overfitting).
