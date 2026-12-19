from sentence_transformers import CrossEncoder

# A small cross-encoder trained on real search queries (MS MARCO): given a
# question and a passage TOGETHER, it scores how well the passage answers it.
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker(model_name=MODEL_NAME):
    """Load a cross-encoder once (downloads the first time, then runs locally)."""
    return CrossEncoder(model_name)


def rerank(reranker, question, results, k=4, min_score=None):
    """Re-score retrieved chunks by reading the question and each chunk together.

    results: (chunk, score) pairs from any search, best first.
    Returns the top k as (chunk, rerank_score), best first.

    Each returned chunk gets a copy of its metadata with 'retrieval_rank' added
    (its position before re-ranking), so you can see what the re-ranker moved.
    Scores are raw model scores: higher = more relevant, and they can be negative.
    If min_score is set, chunks scoring below it are dropped -- possibly all of them,
    which means "nothing in the documents answers this".
    """
    if not results:
        return []

    pairs = [(question, chunk.page_content) for chunk, _ in results]
    scores = reranker.predict(pairs)

    order = sorted(range(len(results)), key=lambda i: scores[i], reverse=True)[:k]
    reranked = []
    for i in order:
        if min_score is not None and scores[i] < min_score:
            continue
        chunk = results[i][0]
        labelled = chunk.model_copy(update={"metadata": {**chunk.metadata, "retrieval_rank": i + 1}})
        reranked.append((labelled, float(scores[i])))
    return reranked


if __name__ == "__main__":
    # Before vs after: hybrid search order, then the re-ranked order.
    import sys
    from pathlib import Path
    from loader import load_documents
    from chunker import chunk_documents
    from embedder import get_embedder
    from vector_store import build_vector_store
    from bm25_search import BM25Index
    from hybrid import hybrid_retrieve
    from retriever import describe_location

    project_root = Path(__file__).resolve().parent.parent
    documents, _ = load_documents(project_root / "docs")
    chunks = chunk_documents(documents)
    store = build_vector_store(chunks, get_embedder())
    bm25 = BM25Index(chunks)
    reranker = get_reranker()

    question = " ".join(sys.argv[1:]) or "What are Project Nightfall's KPIs?"
    print(f"Question: {question}\n")

    candidates = hybrid_retrieve(store, bm25, question, k=20)

    print("BEFORE (hybrid order)")
    for rank, (chunk, score) in enumerate(candidates[:4], start=1):
        preview = " ".join(chunk.page_content.split())[:80]
        print(f"  [{rank}] {score:.4f} | chunk {chunk.metadata['chunk_id']:>3} | {preview}")

    print("\nAFTER (re-ranked)")
    for rank, (chunk, score) in enumerate(rerank(reranker, question, candidates, k=4), start=1):
        preview = " ".join(chunk.page_content.split())[:80]
        moved = chunk.metadata["retrieval_rank"]
        print(f"  [{rank}] {score:+.2f} | chunk {chunk.metadata['chunk_id']:>3} | was #{moved:<2} | {preview}")