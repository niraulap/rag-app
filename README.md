# Chat with your documents (RAG from scratch)

A retrieval-augmented generation (RAG) app: ask questions about your own documents and get answers from Claude that are grounded in those documents, with citations to the exact file and page or line. If the answer isn't in your documents, it says so, often without calling Claude at all.

It started as a basic RAG pipeline in 8 small files (vector search → Claude) and was then upgraded with hybrid search, re-ranking, a relevance cutoff, versioned prompts, a citation check, and a retrieval eval that measured each choice.

## How it works

**Indexing** (runs once, when documents are added)

```
docs/ → Loader → Chunker → Embedder → Vector store (saved to vector_store.json)
```

**Querying** (runs for every question)

```
question
   ├─► BM25 keyword search ──┐
   └─► vector search ────────┴─► RRF merge (top 20)
                                     │
                              cross-encoder re-ranker → best 4
                                     │
                              score cutoff (-7)
                                 ├─ nothing passes → "I couldn't find anything..." (no API call)
                                 └─ chunks pass
                                     │
                              Claude, with the active prompt from prompts.yaml
                                     │
                              citation check → answer + sources
```

Only the Claude call leaves your computer. Embeddings, BM25 and the re-ranker all run locally.

### Why each step is there

| Step | What it does | Why |
|---|---|---|
| **BM25** | Keyword search: scores chunks by shared words, weighting rare words more | Catches exact names, terms and IDs that embeddings blur |
| **Vector search** | Embeds the question and finds chunks with similar meaning | Catches synonyms and paraphrases ("broken" printer vs "malfunctioning") |
| **RRF** (Reciprocal Rank Fusion) | Merges the two ranked lists using ranks only: `score = Σ 1/(60 + rank)` | BM25 and cosine scores are on different scales; ranks can be combined directly |
| **Re-ranker** | A cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads the question and each chunk *together* and rescores them | More accurate than comparing two separate embeddings; picks the best 4 of the top 20 |
| **Score cutoff** | Drops chunks the re-ranker scores below -7 | Removes noise; if nothing passes, refuses without calling Claude (free, and nothing to hallucinate from) |
| **Versioned prompts** | Prompts live in `prompts.yaml` with a version; every answer shows which version produced it | Prompts are part of the system: changes can be compared and rolled back |
| **Citation check** | Code checks every `[n]` points to a chunk that was sent, and every sentence has a citation | Catches invented sources and uncited claims before the answer is shown |

## Retrieval eval

`retrieval_eval.py` runs a golden set of questions with known answer chunks against every search setup. It never calls Claude, so it's free and runs in seconds.

- **Hit@1**: answer chunk ranked first
- **Hit@4**: answer chunk among the 4 sent to Claude
- **MRR**: mean of 1/rank of the answer chunk

Results on the current documents (15 answerable questions, 7 chunks):

| Setup | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| Vector only | 80% | 100% | 0.88 |
| BM25 only | 73% | 100% | 0.84 |
| Hybrid (RRF) | 67% | 100% | 0.83 |
| **Hybrid + re-ranker** | **87%** | 100% | **0.93** |

**What the eval showed**

- **Hybrid + re-ranker is the best setup**, so it's the app's default.
- **Hybrid alone was the worst.** RRF rewards chunks both searches agree on, not necessarily the right one; on a tiny collection both lists contain nearly the same chunks, so it mostly reshuffles. The re-ranker fixes this because it actually reads the text.
- **The two searches fail on different questions**: BM25 missed synonym questions, vector search missed some others. That's the case for combining them.
- **One example misled; the eval didn't.** On a single question ("What are Project Nightfall's KPIs?") the re-ranker looked harmful. Across all 15 it clearly helped.
- **Choosing the cutoff from data.** Answer chunks scored between -5.4 and +9.6; for 4 unanswerable questions every chunk scored -9.2 or lower. A cutoff of -7 keeps all 15 answers and refuses all 4 unanswerable questions. The obvious default of 0 would have wrongly refused 5 real questions.

Hit@4 is 100% for every setup only because 4 chunks is more than half of this small collection; Hit@1 and MRR are the informative numbers here. With 15 questions, one question moves Hit@1 by about 7 points.

## Project structure

```
rag-app/
├── docs/                   your documents (PDF, .txt, .md)
├── src/
│   ├── loader.py           files → pages
│   ├── chunker.py          pages → chunks (with file, page and line)
│   ├── embedder.py         text → vectors (all-MiniLM-L6-v2, local)
│   ├── vector_store.py     store, save, load
│   ├── retriever.py        vector search
│   ├── bm25_search.py      keyword search (BM25)
│   ├── hybrid.py           RRF merge of vector + BM25
│   ├── reranker.py         cross-encoder re-ranking + score cutoff
│   ├── prompt_builder.py   loads the prompt from prompts.yaml, builds the messages
│   ├── generator.py        prompt → Claude → answer
│   ├── citation_check.py   checks the answer's citations
│   ├── formatter.py        answer → answer + sources
│   ├── retrieval_eval.py   compares search setups on the golden set
│   └── app.py              runs everything as a chat
├── prompts.yaml            versioned prompts
├── golden_set.json         eval questions with their answer chunks
├── .env.example
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.12+ and an Anthropic API key from https://console.anthropic.com.

```bash
# 1. Get the code
git clone https://github.com/niraulap/rag-app.git
cd rag-app

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies (sentence-transformers installs PyTorch, so this takes a few minutes)
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env              # then open .env and paste your key

# 5. Add your documents: put PDF, .txt or .md files in docs/
```

The first run downloads the embedding model and the re-ranker from Hugging Face (about 90 MB each). After that they run offline.

## Run

```bash
python src/app.py --rebuild       # first run, or after changing documents
python src/app.py                 # hybrid search + re-ranker (default)
```

Type a question, or `quit` to exit. Before each answer the app shows the retrieved chunks, where each search ranked them (`vector #1, bm25 #2 | was #1`), and their re-ranker scores. After the answer it shows the sources cited and the prompt version.

| Option | Effect |
|---|---|
| `--vector` / `--bm25` | Use only one search instead of hybrid |
| `--no-rerank` | Skip the re-ranker (and the cutoff) |
| `--strict` | Replace answers that fail the citation check with a refusal |
| `--prompt v2` | Use a specific prompt version from `prompts.yaml` |
| `--rebuild` | Rebuild the index from `docs/` |

On quit, the app prints how many answers passed the citation check that session.

```bash
python src/retrieval_eval.py      # compare search setups on the golden set
python src/hybrid.py "question"   # vector vs BM25 vs hybrid, side by side
python src/reranker.py "question" # hybrid order before and after re-ranking
python src/citation_check.py      # citation check on example answers
```

## Changing the prompt

Prompts live in `prompts.yaml`. Don't edit an existing version; add a new one:

1. Copy the `v1` block, rename it `v2`, and change it (add a `notes:` line saying what changed).
2. Try it without switching: `python src/app.py --prompt v2`.
3. If it's better, set `active: v2` at the top. Keep `v1` in the file so you can switch back.

The refusal sentence is defined in the prompt and shared with the citation check, so they can't drift apart.

## Settings you can tune

| Setting | File | Default | Effect |
|---|---|---|---|
| `chunk_size` / `chunk_overlap` | `chunker.py` | 800 / 150 characters | Smaller: precise matches, less context. Larger: more context, blurrier matches |
| `TOP_K` | `app.py` | 4 | Chunks sent to Claude |
| `CANDIDATES` | `app.py` | 20 | Chunks each search returns before merging and re-ranking |
| `RERANK_MIN_SCORE` | `app.py` | -7.0 | Re-ranker cutoff; re-check with `retrieval_eval.py` after changing documents |
| `MODEL_NAME` | `reranker.py` | ms-marco-MiniLM-L-6-v2 | e.g. `BAAI/bge-reranker-base`: stronger, larger download |
| `MODEL_NAME` | `embedder.py` | all-MiniLM-L6-v2 | Reads at most ~256 tokens per chunk |
| `MODEL_NAME` | `generator.py` | claude-haiku-5-5 | A stronger model follows the rules better and costs more |

Run `python src/app.py --rebuild` after changing chunking or the embedding model.

## Troubleshooting

| Error | Cause and fix |
|---|---|
| `externally-managed-environment` | You're installing into the system Python. Create and activate the venv (Setup step 2). |
| `ModuleNotFoundError` | The venv isn't active, or dependencies changed. Run `source venv/bin/activate` and `pip install -r requirements.txt`. |
| `FileNotFoundError: prompts.yaml` or `golden_set.json` | These belong in the project root, not in `src/` or `docs/`. |
| `Illegal header value b'Bearer '` | The API key is empty: `.env` is missing, in the wrong folder, or not named exactly `.env`. |
| `401 invalid x-api-key` | The key is wrong or expired. Create a new one in the Anthropic Console. |
| Answers about old documents | The saved index is out of date. Run with `--rebuild`. |
| A file shows under "Skipped" | Unsupported type (e.g. `.docx`), or a scanned PDF with no text layer (needs OCR). |

## Limitations and next steps

This is a learning project, not a production system.

**Known limitations**
- **Small document set.** 7 chunks is too few for hybrid search to show its full benefit, and too few for the eval numbers to be precise.
- **`.docx` files are skipped.** The loader reads PDF, `.txt` and `.md` only.
- **Lists split across chunks.** The re-ranker judges each chunk alone, so the second half of a list can score below the cutoff and be dropped ("What are our office rules?" lost the second half). A fix is neighbor expansion: also send the chunk before and after each chosen one.
- **Vocabulary gaps.** A question using a word the documents never use ("KPIs" vs "success will be measured by") is harder for every search; query rewriting would help.
- **The citation check is rule-based.** It confirms citations exist and point to real chunks, but not that the chunk supports the claim. That needs an LLM-judged faithfulness eval (e.g. RAGAS).
- No conversation memory, no access control, no incremental indexing, and the index is a JSON file.

**Next steps**
- Generation eval: faithfulness and answer correctness on a golden set of questions and reference answers
- Run the evals in CI so a change that lowers quality fails the build
- Neighbor expansion, `.docx` support, and a larger document set
- Tracing and monitoring: latency, cost per question, refusal and citation-check rates
