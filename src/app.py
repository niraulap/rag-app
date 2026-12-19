import sys
from pathlib import Path

from dotenv import load_dotenv

from loader import load_documents
from chunker import chunk_documents
from embedder import get_embedder
from vector_store import build_vector_store, save_vector_store, load_vector_store
from retriever import retrieve
from bm25_search import BM25Index
from hybrid import hybrid_retrieve
from reranker import get_reranker, rerank
from prompt_builder import build_messages, load_prompt
from generator import get_llm, generate
from formatter import format_response, format_retrieved
from citation_check import check_citations, describe_problems

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_FOLDER = PROJECT_ROOT / "docs"
STORE_FILE = PROJECT_ROOT / "vector_store.json"
TOP_K = 4
CANDIDATES = 20     # how many each search returns before merging
MODES = ("hybrid", "vector", "bm25")
RERANK_MIN_SCORE = -7.0   # chosen with retrieval_eval.py: keeps 15/15 answers, refuses 4/4 unanswerable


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
    mode = next((m for m in MODES if f"--{m}" in sys.argv), "hybrid")
    use_rerank = "--no-rerank" not in sys.argv
    strict = "--strict" in sys.argv   # strict: replace answers that fail the citation check
    # --prompt v2 picks a version from prompts.yaml; default is the file's 'active' one
    prompt_version = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else None
    prompt = load_prompt(prompt_version)

    embedder = get_embedder()
    store = get_store(embedder, rebuild=rebuild)
    bm25 = BM25Index.from_vector_store(store)   # keyword index over the same chunks
    reranker = get_reranker() if use_rerank else None
    llm = get_llm()
    print(f"Search mode: {mode}" + (" + re-ranker" if use_rerank else ""))
    print(f"Prompt: {prompt['version']} ({prompt['notes']})")

    answered = passed = 0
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

        # With the re-ranker: fetch a wide net of candidates, then let it pick the best TOP_K.
        fetch = CANDIDATES if use_rerank else TOP_K
        if mode == "vector":
            results = retrieve(store, question, k=fetch)
        elif mode == "bm25":
            results = bm25.search(question, k=fetch)
        else:
            results = hybrid_retrieve(store, bm25, question, k=fetch, candidates=CANDIDATES)
        if use_rerank:
            results = rerank(reranker, question, results, k=TOP_K, min_score=RERANK_MIN_SCORE)
            if not results:
                # Nothing relevant: refuse here instead of letting Claude guess (and pay for nothing)
                print("\nClaude: I couldn't find anything in your documents that answers that.")
                continue
        print("\n" + format_retrieved(results))
        result = generate(llm, build_messages(question, results, prompt))

        # Check the citations BEFORE showing the answer (guardrail, no model involved)
        report = check_citations(result["answer"], n_chunks=len(results), refusal=prompt["refusal"])
        answered += 1
        passed += report["ok"]
        if report["ok"]:
            print("\nClaude: " + format_response(result["answer"], results))
            print(f"  (prompt {prompt['version']})")
        elif strict:
            print("\nClaude: I couldn't give a properly sourced answer to that.")
            print("  (blocked by citation check: " + "; ".join(describe_problems(report)) + ")")
        else:
            print("\nClaude: " + format_response(result["answer"], results))
            print("\n  WARNING, citation check failed:")
            for problem in describe_problems(report):
                print(f"    - {problem}")

    if answered:
        print(f"\nCitation check: {passed}/{answered} answers passed this session")


if __name__ == "__main__":
    main()