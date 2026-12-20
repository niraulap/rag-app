import sys
from pathlib import Path

from dotenv import load_dotenv

from loader import load_documents
from chunker import chunk_documents
from embedder import get_embedder
from vector_store import build_vector_store, save_vector_store, load_vector_store
from retriever import retrieve
from prompt_builder import build_messages
from generator import get_llm, generate
from formatter import format_response, format_retrieved

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_FOLDER = PROJECT_ROOT / "docs"
STORE_FILE = PROJECT_ROOT / "vector_store.json"
TOP_K = 4


def get_store(embedder, rebuild=False):
    """Reuse the saved index if there is one; otherwise build it from the documents."""
    if STORE_FILE.exists() and not rebuild:
        print(f"Loading saved index from {STORE_FILE.name}")
        return load_vector_store(STORE_FILE, embedder)

    documents, skipped = load_documents(DOCS_FOLDER)
    for name, reason in skipped:
        print(f"  skipped {name}: {reason}")
    if not documents:
        sys.exit(f"No documents found in {DOCS_FOLDER}. Add PDF, .txt or .md files.")

    chunks = chunk_documents(documents)
    store = build_vector_store(chunks, embedder)
    save_vector_store(store, STORE_FILE)
    print(f"Indexed {len(documents)} pages as {len(chunks)} chunks (saved to {STORE_FILE.name})")
    return store


def main():
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    rebuild = "--rebuild" in sys.argv

    embedder = get_embedder()
    store = get_store(embedder, rebuild=rebuild)
    llm = get_llm()

    print("\nAsk a question about your documents (type 'quit' to stop).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            break
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        results = retrieve(store, question, k=TOP_K)
        print("\n" + format_retrieved(results))
        result = generate(llm, build_messages(question, results))
        print("\nClaude: " + format_response(result["answer"], results))


if __name__ == "__main__":
    main()