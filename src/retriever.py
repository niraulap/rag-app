def describe_location(metadata):
    """Human-readable place a chunk came from, e.g. 'notes.pdf, page 2' or 'Bird.txt, line 14'."""
    if metadata.get("page") is not None:
        return f"{metadata['source']}, page {metadata['page']}"
    return f"{metadata['source']}, line {metadata['line']}"


def retrieve(store, question, k=4, min_score=None):
    """Find the k chunks most similar to the question.

    Returns a list of (chunk, score) pairs, best first.
    If min_score is set, weaker matches are dropped.
    """
    results = store.similarity_search_with_score(question, k=k)
    if min_score is not None:
        results = [(chunk, score) for chunk, score in results if score >= min_score]
    return results


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from loader import load_documents
    from chunker import chunk_documents
    from embedder import get_embedder
    from vector_store import build_vector_store

    project_root = Path(__file__).resolve().parent.parent
    documents, _ = load_documents(project_root / "docs")
    store = build_vector_store(chunk_documents(documents), get_embedder())

    question = " ".join(sys.argv[1:]) or "What is project nightfall?"
    print(f"Question: {question}\n")

    for rank, (chunk, score) in enumerate(retrieve(store, question, k=4), start=1):
        print(f"[{rank}] score {score:.3f} | {describe_location(chunk.metadata)}")
        print(f"    {chunk.page_content[:150]!r}\n")