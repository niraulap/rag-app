from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(path):
    """One Document per page that has text."""
    docs = []
    reader = PdfReader(path)
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": path.name, "page": page_num},
            ))
    return docs


def load_text(path):
    """A .txt or .md file becomes one Document (page 1)."""
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": path.name, "page": None})]


LOADERS = {".pdf": load_pdf, ".txt": load_text, ".md": load_text}


def load_documents(folder):
    """Load every supported file in a folder (and its subfolders).

    Returns (documents, skipped) where skipped lists files that were not loaded and why.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    documents, skipped = [], []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue                                    # skip folders and hidden files like .DS_Store

        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            skipped.append((path.name, "unsupported file type"))
            continue

        try:
            loaded = loader(path)
        except Exception as error:                      # e.g. a corrupted PDF
            skipped.append((path.name, f"could not read: {error}"))
            continue

        if not loaded:
            skipped.append((path.name, "no text found (scanned or empty?)"))
        documents.extend(loaded)

    return documents, skipped


if __name__ == "__main__":
    docs_folder = Path(__file__).resolve().parent.parent / "docs"
    documents, skipped = load_documents(docs_folder)

    print(f"Loaded {len(documents)} pages from {docs_folder.name}/")
    pages_per_file = {}
    for doc in documents:
        pages_per_file[doc.metadata["source"]] = pages_per_file.get(doc.metadata["source"], 0) + 1
    for name, count in pages_per_file.items():
        print(f"  {name}: {count} page(s)")

    if skipped:
        print("\nSkipped:")
        for name, reason in skipped:
            print(f"  {name}: {reason}")

    if documents:
        first = documents[0]
        print(f"\nFirst page preview ({first.metadata['source']}, page {first.metadata['page']}):")
        print(first.page_content[:200])
