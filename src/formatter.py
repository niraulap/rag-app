import re

from retriever import describe_location


def cited_numbers(answer):
    """Find citation numbers like [1] or [2] in the answer, in order of first use."""
    numbers = []
    for match in re.findall(r"\[(\d+)\]", answer):
        n = int(match)
        if n not in numbers:
            numbers.append(n)
    return numbers


def format_response(answer, results):
    """Answer text followed by the sources it actually cited."""
    lines = [answer.strip(), ""]
    used = [n for n in cited_numbers(answer) if 1 <= n <= len(results)]

    if used:
        lines.append("Sources:")
        for n in used:
            chunk, score = results[n - 1]
            lines.append(f"  [{n}] {describe_location(chunk.metadata)}  (score {score:.2f})")
    else:
        lines.append("Sources: none cited")
    return "\n".join(lines)


def format_retrieved(results, preview_chars=150):
    """List every retrieved chunk with its rank, score, location and a short preview."""
    lines = [f"Retrieved chunks (top {len(results)}):"]
    for n, (chunk, score) in enumerate(results, start=1):
        preview = " ".join(chunk.page_content.split())[:preview_chars]
        m = chunk.metadata
        found_by = ""
        if "vector_rank" in m:   # hybrid mode: show where each search ranked this chunk
            v = f"#{m['vector_rank']}" if m["vector_rank"] else "-"
            b = f"#{m['bm25_rank']}" if m["bm25_rank"] else "-"
            found_by = f" | vector {v}, bm25 {b}"
        if "retrieval_rank" in m:   # re-ranked: show where it was before
            found_by += f" | was #{m['retrieval_rank']}"
        lines.append(f"  [{n}] score {score:.4f} | {describe_location(m)}{found_by}")
        lines.append(f"      {preview}...")
    return "\n".join(lines)


if __name__ == "__main__":
    from langchain_core.documents import Document

    results = [
        (Document(page_content="...", metadata={"source": "Bird.txt", "page": None, "line": 12}), 0.71),
        (Document(page_content="...", metadata={"source": "ml_notes.pdf", "page": 2, "line": 1}), 0.58),
        (Document(page_content="...", metadata={"source": "notes.md", "page": None, "line": 1}), 0.40),
    ]
    print(format_response("Birds eat seeds [1] and insects [1][2].", results))
    print()
    print(format_retrieved(results))
    print()
    print(format_response("I don't know based on these documents.", results))