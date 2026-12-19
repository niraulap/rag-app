from pathlib import Path

import yaml

from retriever import describe_location

PROMPTS_FILE = Path(__file__).resolve().parent.parent / "prompts.yaml"


def load_prompt(version=None, path=PROMPTS_FILE):
    """Load one prompt version from prompts.yaml (the 'active' one if version is None).

    Returns {"version", "system", "refusal", "notes"}.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    version = version or config["active"]
    if version not in config["versions"]:
        raise ValueError(f"Prompt version '{version}' not in {path.name}. "
                         f"Available: {', '.join(config['versions'])}")
    entry = config["versions"][version]
    return {
        "version": version,
        "system": entry["system"].format(refusal=entry["refusal"]).strip(),
        "refusal": entry["refusal"],
        "notes": entry.get("notes", ""),
    }


def format_context(results):
    """Number each retrieved chunk and label where it came from."""
    blocks = []
    for number, (chunk, score) in enumerate(results, start=1):
        blocks.append(f"[{number}] ({describe_location(chunk.metadata)})\n{chunk.page_content}")
    return "\n\n".join(blocks)


def build_messages(question, results, prompt=None):
    """Return the messages to send to the model: rules + context, then the question.
    prompt: a dict from load_prompt(); defaults to the active version in prompts.yaml."""
    prompt = prompt or load_prompt()
    context = format_context(results) if results else "(no relevant snippets were found)"
    system = f"{prompt['system']}\n\nContext:\n{context}"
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