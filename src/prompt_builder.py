from retriever import describe_location

SYSTEM_RULES = (
    "You answer questions using only the context snippets provided below.\n"
    "Rules:\n"
    "1. Use only information in the context. Do not use outside knowledge.\n"
    "2. Cite the snippets you used, like [1] or [2], right after the statement they support.\n"
    "3. If the context does not contain the answer, say: \"I don't know based on these documents.\"\n"
    "4. Keep the answer short and clear."
)


def format_context(results):
    """Number each retrieved chunk and label where it came from."""
    blocks = []
    for number, (chunk, score) in enumerate(results, start=1):
        blocks.append(f"[{number}] ({describe_location(chunk.metadata)})\n{chunk.page_content}")
    return "\n\n".join(blocks)


def build_messages(question, results):
    """Return the messages to send to the model: rules + context, then the question."""
    context = format_context(results) if results else "(no relevant snippets were found)"
    system = f"{SYSTEM_RULES}\n\nContext:\n{context}"
    return [("system", system), ("human", question)]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from loader import load_documents
    from chunker import chunk_documents
    from embedder import get_embedder
    from vector_store import build_vector_store
    from retriever import retrieve

    project_root = Path(__file__).resolve().parent.parent
    documents, _ = load_documents(project_root / "docs")
    store = build_vector_store(chunk_documents(documents), get_embedder())

    question = " ".join(sys.argv[1:]) or "What is project nightfall?"
    messages = build_messages(question, retrieve(store, question, k=2))

    for role, text in messages:
        print(f"===== {role.upper()} =====")
        print(text)
        print()