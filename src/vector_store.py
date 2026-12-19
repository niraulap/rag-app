from langchain_core.vectorstores import InMemoryVectorStore


def build_vector_store(chunks, embedder):
    """Embed every chunk and store vector + text + metadata together."""
    store = InMemoryVectorStore(embedding=embedder)
    store.add_documents(chunks)
    return store


def save_vector_store(store, path):
    """Write the store to a JSON file so it doesn't have to be rebuilt next time."""
    store.dump(str(path))


def load_vector_store(path, embedder):
    """Read a saved store back. Must use the same embedder it was built with."""
    return InMemoryVectorStore.load(str(path), embedding=embedder)


if __name__ == "__main__":
    from pathlib import Path
    from loader import load_documents
    from chunker import chunk_documents
    from embedder import get_embedder

    project_root = Path(__file__).resolve().parent.parent
    documents, _ = load_documents(project_root / "docs")
    chunks = chunk_documents(documents)
    embedder = get_embedder()

    store = build_vector_store(chunks, embedder)
    print(f"Stored {len(store.store)} chunks")

    first_id, first_entry = next(iter(store.store.items()))
    print(f"\nOne stored entry (id {first_id[:8]}...):")
    print(f"  text:     {first_entry['text'][:80]!r}")
    print(f"  metadata: {first_entry['metadata']}")
    print(f"  vector:   {len(first_entry['vector'])} numbers, starting {[round(float(x), 3) for x in first_entry['vector'][:3]]}")

    save_path = project_root / "vector_store.json"
    save_vector_store(store, save_path)
    reloaded = load_vector_store(save_path, embedder)
    print(f"\nSaved to {save_path.name} and reloaded: {len(reloaded.store)} chunks")