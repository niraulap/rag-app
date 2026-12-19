from retriever import retrieve


def rrf_merge(ranked_lists, k=60):
    """Reciprocal Rank Fusion: merge several ranked lists using ranks only.

    ranked_lists: lists of (chunk, score), best first.
    Each chunk earns 1 / (k + rank) from every list it appears in, so chunks
    that both searches like rise to the top. The original scores are ignored,
    which is why BM25 scores (0-20+) and cosine scores (0-1) can be combined.

    Returns (chunk, rrf_score) pairs, best first.
    """
    scores, chunks = {}, {}
    for ranked in ranked_lists:
        for rank, (chunk, _) in enumerate(ranked, start=1):
            cid = chunk.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
            chunks[cid] = chunk
    order = sorted(scores, key=scores.get, reverse=True)
    return [(chunks[cid], scores[cid]) for cid in order]


def hybrid_retrieve(store, bm25_index, question, k=4, candidates=20):
    """Run vector search and BM25 search, merge with RRF, keep the top k.

    Each returned chunk gets a copy of its metadata with 'vector_rank' and
    'bm25_rank' added (None = not in that list), so the app can show
    which search found it.
    """
    vector_results = retrieve(store, question, k=candidates)
    bm25_results = bm25_index.search(question, k=candidates)

    vector_rank = {c.metadata["chunk_id"]: r for r, (c, _) in enumerate(vector_results, start=1)}
    bm25_rank = {c.metadata["chunk_id"]: r for r, (c, _) in enumerate(bm25_results, start=1)}

    merged = []
    for chunk, score in rrf_merge([vector_results, bm25_results])[:k]:
        cid = chunk.metadata["chunk_id"]
        labelled = chunk.model_copy(update={"metadata": {
            **chunk.metadata,
            "vector_rank": vector_rank.get(cid),
            "bm25_rank": bm25_rank.get(cid),
        }})
        merged.append((labelled, score))
    return merged


if __name__ == "__main__":
    # Side-by-side: vector only vs BM25 only vs hybrid, for one question.
    import sys
    from pathlib import Path
    from loader import load_documents
    from chunker import chunk_documents
    from embedder import get_embedder
    from vector_store import build_vector_store
    from bm25_search import BM25Index
    from retriever import describe_location

    project_root = Path(__file__).resolve().parent.parent
    documents, _ = load_documents(project_root / "docs")
    chunks = chunk_documents(documents)
    store = build_vector_store(chunks, get_embedder())
    bm25 = BM25Index(chunks)

    question = " ".join(sys.argv[1:]) or "What are Project Nightfall's KPIs?"
    print(f"Question: {question}\n")

    def show(title, results):
        print(title)
        for rank, (chunk, score) in enumerate(results, start=1):
            preview = " ".join(chunk.page_content.split())[:80]
            print(f"  [{rank}] {score:.4f} | chunk {chunk.metadata['chunk_id']:>3} | "
                  f"{describe_location(chunk.metadata)} | {preview}")
        print()

    show("VECTOR ONLY", retrieve(store, question, k=4))
    show("BM25 ONLY", bm25.search(question, k=4))
    show("HYBRID (RRF)", hybrid_retrieve(store, bm25, question, k=4))