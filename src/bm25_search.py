import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# Very common words carry almost no signal for keyword search, so we drop them.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "it", "its",
    "this", "that", "these", "those", "what", "which", "who", "how", "when", "where",
    "why", "do", "does", "did", "can", "should", "would", "i", "we", "you", "our", "my",
}


def tokenize(text):
    """Lowercase, split into words, drop stopwords: 'Project Nightfall's KPIs?' -> ['project', 'nightfall', 's', 'kpis']."""
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOPWORDS]


class BM25Index:
    """Keyword search over the same chunks the vector store holds."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(chunk.page_content) for chunk in chunks])

    @classmethod
    def from_vector_store(cls, store):
        """Reuse the chunks already saved in the vector store, so nothing is re-chunked."""
        chunks = [
            Document(page_content=entry["text"], metadata=entry["metadata"])
            for entry in store.store.values()
        ]
        return cls(chunks)

    def search(self, question, k=4):
        """Return the k best keyword matches as (chunk, score) pairs, best first.
        Chunks that share no words with the question (score 0) are left out."""
        scores = self.bm25.get_scores(tokenize(question))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from loader import load_documents
    from chunker import chunk_documents
    from retriever import describe_location

    project_root = Path(__file__).resolve().parent.parent
    documents, _ = load_documents(project_root / "docs")
    index = BM25Index(chunk_documents(documents))

    question = " ".join(sys.argv[1:]) or "What are Project Nightfall's KPIs?"
    print(f"Question: {question}")
    print(f"Keywords: {tokenize(question)}\n")

    for rank, (chunk, score) in enumerate(index.search(question, k=4), start=1):
        print(f"[{rank}] BM25 {score:.2f} | {describe_location(chunk.metadata)}")
        print(f"    {chunk.page_content[:150]!r}\n")