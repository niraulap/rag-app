"""
Retrieval eval: does each search setup put the answer chunk in front of Claude?
No Claude calls -- everything runs locally and costs nothing.

Run:  python src/retrieval_eval.py            (vector, bm25, hybrid, hybrid + MiniLM re-ranker)
      Questions with "answer_chunks": [] are unanswerable; they are only used to pick the
      re-ranker score cutoff (see the last table).
      python src/retrieval_eval.py --bge      (also test the bigger BAAI/bge-reranker-base)

Metrics (k = TOP_K chunks sent to Claude):
  Hit@1  share of questions where an answer chunk is ranked first
  Hit@k  share of questions where an answer chunk is in the top k
  MRR    mean of 1/rank of the first answer chunk (rank 1 -> 1.0, rank 2 -> 0.5, missing -> 0)
"""
import json
import sys
from pathlib import Path

from loader import load_documents
from chunker import chunk_documents
from embedder import get_embedder
from vector_store import build_vector_store
from retriever import retrieve
from bm25_search import BM25Index
from hybrid import hybrid_retrieve
from reranker import get_reranker, rerank

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FILE = PROJECT_ROOT / "golden_set.json"
TOP_K = 4
CANDIDATES = 20


def first_hit_rank(results, answer_chunks):
    """1-based rank of the first answer chunk in the results, or None if it isn't there."""
    for rank, (chunk, _) in enumerate(results, start=1):
        if chunk.metadata["chunk_id"] in answer_chunks:
            return rank
    return None


def cutoff_table(reranker, store, bm25, answerable, unanswerable):
    """For several cutoffs: how many answerable questions keep their answer chunk,
    and how many unanswerable questions are correctly refused (every chunk below the cutoff)."""
    def all_scores(q):
        return rerank(reranker, q, hybrid_retrieve(store, bm25, q, k=CANDIDATES), k=CANDIDATES)

    answer_scores = []          # best score among the answer chunks, per answerable question
    for item in answerable:
        scored = all_scores(item["question"])
        hits = [s for c, s in scored if c.metadata["chunk_id"] in item["answer_chunks"]]
        answer_scores.append(max(hits) if hits else float("-inf"))
    top_scores = [all_scores(item["question"])[0][1] for item in unanswerable]

    print("\nRe-ranker score cutoff (hybrid+MiniLM):\n")
    print("  best answer-chunk score, answerable:   " + ", ".join(f"{s:+.1f}" for s in sorted(answer_scores)))
    print("  top score, unanswerable:               " + ", ".join(f"{s:+.1f}" for s in sorted(top_scores)))
    print(f"\n  {'cutoff':>7}{'answer kept':>14}{'unanswerable refused':>23}")
    for cutoff in (-5, -3, -1, 0, 1, 3):
        kept = sum(s >= cutoff for s in answer_scores)
        refused = sum(s < cutoff for s in top_scores)
        print(f"  {cutoff:>+7}{kept:>8}/{len(answer_scores):<5}{refused:>14}/{len(top_scores)}")


def main():
    golden_all = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    golden = [g for g in golden_all if g["answer_chunks"]]          # answerable
    unanswerable = [g for g in golden_all if not g["answer_chunks"]]

    documents, _ = load_documents(PROJECT_ROOT / "docs")
    chunks = chunk_documents(documents)
    store = build_vector_store(chunks, get_embedder())
    bm25 = BM25Index(chunks)

    rerankers = {"MiniLM": get_reranker()}
    if "--bge" in sys.argv:
        rerankers["bge"] = get_reranker("BAAI/bge-reranker-base")

    # Each setup: question -> ranked (chunk, score) list, already cut to TOP_K
    setups = {
        "vector": lambda q: retrieve(store, q, k=TOP_K),
        "bm25": lambda q: bm25.search(q, k=TOP_K),
        "hybrid": lambda q: hybrid_retrieve(store, bm25, q, k=TOP_K, candidates=CANDIDATES),
    }
    for name, model in rerankers.items():
        setups[f"hybrid+{name}"] = (
            lambda q, m=model: rerank(m, q, hybrid_retrieve(store, bm25, q, k=CANDIDATES), k=TOP_K)
        )

    # ranks[setup][i] = rank of the first answer chunk for question i (None = missed)
    ranks = {name: [] for name in setups}
    for item in golden:
        for name, search in setups.items():
            ranks[name].append(first_hit_rank(search(item["question"]), set(item["answer_chunks"])))

    # ---- Summary table ----
    n = len(golden)
    print(f"\n{n} answerable questions, top {TOP_K} chunks sent to Claude, {len(chunks)} chunks in the index\n")
    print(f"{'setup':<18}{'Hit@1':>8}{'Hit@' + str(TOP_K):>8}{'MRR':>8}")
    print("-" * 42)
    for name, r in ranks.items():
        hit1 = sum(x == 1 for x in r) / n
        hit = sum(x is not None for x in r) / n
        mrr = sum(1 / x for x in r if x is not None) / n
        print(f"{name:<18}{hit1:>8.0%}{hit:>8.0%}{mrr:>8.2f}")

    # ---- Per-question detail: where did the answer land? ----
    print("\nRank of the answer chunk per question (- = not in top 4):\n")
    names = list(setups)
    print(f"{'question':<52}{'type':<14}" + "".join(f"{s[:12]:>13}" for s in names))
    for i, item in enumerate(golden):
        row = "".join(f"{('#' + str(ranks[s][i])) if ranks[s][i] else '-':>13}" for s in names)
        print(f"{item['question'][:50]:<52}{item['type']:<14}{row}")

    if unanswerable:
        cutoff_table(rerankers["MiniLM"], store, bm25, golden, unanswerable)


if __name__ == "__main__":
    main()