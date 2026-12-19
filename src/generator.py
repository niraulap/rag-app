from langchain_anthropic import ChatAnthropic

MODEL_NAME = "claude-haiku-5-5"


def get_llm(model_name=MODEL_NAME, max_tokens=1024):
    """Connect to Claude. The API key is read from the ANTHROPIC_API_KEY environment variable."""
    return ChatAnthropic(model=model_name, max_tokens=max_tokens)


def generate(llm, messages):
    """Send the messages to Claude and return the answer text plus token usage."""
    response = llm.invoke(messages)
    usage = response.usage_metadata or {}
    return {
        "answer": response.text,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from dotenv import load_dotenv
    from loader import load_documents
    from chunker import chunk_documents
    from embedder import get_embedder
    from vector_store import build_vector_store
    from retriever import retrieve
    from prompt_builder import build_messages

    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env", override=True)     # read ANTHROPIC_API_KEY from rag-app/.env

    documents, _ = load_documents(project_root / "docs")
    store = build_vector_store(chunk_documents(documents), get_embedder())

    question = " ".join(sys.argv[1:]) or "What is project nightfall?"
    messages = build_messages(question, retrieve(store, question, k=4))
    result = generate(get_llm(), messages)

    print(f"Question: {question}\n")
    print(f"Answer:\n{result['answer']}\n")
    print(f"Tokens: {result['input_tokens']} in, {result['output_tokens']} out")