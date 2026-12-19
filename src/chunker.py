from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size=800, chunk_overlap=150):
    """Split each Document into overlapping chunks and label where each chunk came from."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,          # max characters per chunk
        chunk_overlap=chunk_overlap,    # characters shared with the previous chunk
        add_start_index=True,           # record where each chunk starts in its document
    )

    chunks = []
    for doc in documents:
        for piece in splitter.split_documents([doc]):
            start = piece.metadata["start_index"]
            piece.metadata["line"] = doc.page_content[:start].count("\n") + 1
            piece.metadata["chunk_id"] = len(chunks)
            chunks.append(piece)
    return chunks


if __name__ == "__main__":
    from pathlib import Path
    from loader import load_documents

    docs_folder = Path(__file__).resolve().parent.parent / "docs"
    documents, _ = load_documents(docs_folder)
    chunks = chunk_documents(documents)

    print(f"{len(documents)} pages → {len(chunks)} chunks\n")
    for chunk in chunks:
        m = chunk.metadata
        print(f"chunk {m['chunk_id']} | {m['source']} | page {m['page']} | line {m['line']} | "
              f"{len(chunk.page_content)} chars")
        print(f"  {chunk.page_content[:120]!r}\n")

