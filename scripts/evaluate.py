"""Run the article-level retrieval evaluation with the real embedding model.

Usage: python scripts/evaluate.py [--method semantic|hybrid] [--queries ...] [--out ...]
Default output: eval/results/baseline.json (semantic) or eval/results/hybrid.json (hybrid).
Needs the embedding model (downloaded once, then cached). Not run in CI.
"""

import argparse
import json
import pickle
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.config import EMBEDDING_MODEL, ROOT, VEC_DIR
from legal_rag.evaluation import evaluate, format_report, load_queries
from legal_rag.hybrid import build_bm25, hybrid_search
from legal_rag.rag import semantic_search


def main() -> None:
    """Load index + model, evaluate, print the table and misses, save the JSON report."""
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic text on the Windows console
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["semantic", "hybrid"], default="semantic")
    parser.add_argument("--queries", type=Path, default=ROOT / "eval" / "queries.csv")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    default_name = "baseline.json" if args.method == "semantic" else "hybrid.json"
    out = args.out or ROOT / "eval" / "results" / default_name

    import faiss
    from sentence_transformers import SentenceTransformer

    index = faiss.read_index(str(VEC_DIR / "faiss_index.bin"))
    with open(VEC_DIR / "metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    model = SentenceTransformer(EMBEDDING_MODEL)

    search = semantic_search
    if args.method == "hybrid":
        search = partial(hybrid_search, bm25=build_bm25(metadata))
    report = evaluate(load_queries(args.queries), index, metadata, model, search=search)
    print(f"Method: {args.method}")
    print(format_report(report))

    misses = [d for d in report["details"] if d["recall@5"] == 0.0]
    print(f"\nQuestions with no expected article in the top 5: {len(misses)}")
    for d in misses:
        print(f"  [{d['lang']}] {d['question']}")
        print(f"       expected={d['expected_ids']} got={d['returned_ids']}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
