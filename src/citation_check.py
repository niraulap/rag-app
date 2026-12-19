import re

# Default refusal sentence; the app passes the one from the active prompt in prompts.yaml
REFUSAL = "i don't know based on these documents"

CITATION = re.compile(r"\[(\d+)\]")


def split_sentences(answer):
    """Split an answer into sentences. A citation written after the period ('... read. [1]')
    is attached back to the sentence before it."""
    pieces = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    sentences = []
    for piece in pieces:
        piece = piece.strip(" -*•")
        if not piece:
            continue
        if sentences and re.fullmatch(r"(\[\d+\]\s*)+[.!?]?", piece):
            sentences[-1] += " " + piece          # a stray "[1]" belongs to the previous sentence
        else:
            sentences.append(piece)
    return sentences


def check_citations(answer, n_chunks, refusal=REFUSAL):
    """Rule-based checks on Claude's answer. No model involved.

    Level 1: every [n] must point to a chunk that was actually sent (1..n_chunks),
             and a non-refusal answer must cite at least one chunk.
    Level 2: every real sentence must carry at least one [n].

    Returns a dict:
      ok        True if the answer passes
      refusal   True if Claude said it doesn't know (no citations needed)
      cited     citation numbers used, in order of first use
      invalid   citation numbers that point to no chunk
      uncited   sentences without any citation
    """
    refusal_text = refusal.lower().rstrip(".").replace("\u2019", "'")
    normalized = answer.lower().replace("\u2019", "'")
    refusal = refusal_text in normalized

    cited = []
    for n in (int(x) for x in CITATION.findall(answer)):
        if n not in cited:
            cited.append(n)
    invalid = [n for n in cited if not 1 <= n <= n_chunks]

    uncited = []
    for sentence in split_sentences(answer):
        if CITATION.search(sentence):
            continue
        if refusal_text in sentence.lower().replace("\u2019", "'"):
            continue                               # the refusal itself needs no citation
        if sentence.endswith(":") or len(sentence.split()) < 4:
            continue                               # lead-ins like "Here's what it says:" or fragments
        uncited.append(sentence)

    if refusal and not cited:
        ok = True                                  # a clean "I don't know"
    else:
        ok = bool(cited) and not invalid and not uncited

    return {"ok": ok, "refusal": refusal, "cited": cited, "invalid": invalid, "uncited": uncited}


def describe_problems(report):
    """Human-readable list of what failed."""
    problems = []
    if not report["cited"] and not report["refusal"]:
        problems.append("no citations at all")
    if report["invalid"]:
        problems.append(f"cites sources that were not provided: {report['invalid']}")
    for sentence in report["uncited"]:
        problems.append(f"uncited sentence: \"{sentence[:80]}\"")
    return problems


if __name__ == "__main__":
    examples = [
        ("Good answer", "Success is measured by presentations [1] and meetings avoided [2]."),
        ("Citation after period", "Success is measured by presentations. [1]"),
        ("Refusal", "I don't know based on these documents."),
        ("No citations", "Success is measured by how many presentations you give."),
        ("Invalid source", "Success is measured by presentations [1] and salary reviews [5]."),
        ("Uncited sentence", "Success is measured by presentations [1]. The team also reviews performance quarterly."),
    ]
    for name, answer in examples:
        report = check_citations(answer, n_chunks=2)
        verdict = "PASS" if report["ok"] else "FAIL"
        print(f"{verdict}  {name}: {answer}")
        for problem in describe_problems(report):
            print(f"        - {problem}")