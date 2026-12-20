# Chat with your documents (RAG from scratch)

> **This is the code from the video.** For the upgraded version with hybrid search (BM25 + vector), cross-encoder re-ranking, a relevance cutoff, versioned prompts, a citation check and a retrieval eval, see [rag-app-2](https://github.com/niraulap/rag-app-2).

A small retrieval-augmented generation (RAG) app: ask questions about your own documents and get answers from Claude that are grounded in those documents, with citations to the exact file and page or line. If the answer isn't in your documents, it says so.

Built in 8 small Python files, one per step, so each piece can be run and understood on its own.

## How it works

**Indexing** (runs once, when documents are added)

```
docs/ → Loader → Chunker → Embedder → Vector store (saved to vector_store.json)
```

**Querying** (runs for every question)

```
question → Retriever → Prompt builder → Generator (Claude) → Formatter → answer + sources
```

Only the Generator leaves your computer (it calls Anthropic's API). Embeddings are computed locally.

## Project structure

```
rag-app/
├── docs/                  your documents (PDF, .txt, .md)
├── src/
│   ├── loader.py          1. files → pages
│   ├── chunker.py         2. pages → chunks
│   ├── embedder.py        3. text → vectors
│   ├── vector_store.py    4. store, save, load
│   ├── retriever.py       5. question → top chunks
│   ├── prompt_builder.py  6. chunks → prompt
│   ├── generator.py       7. prompt → Claude → answer
│   ├── formatter.py       8. answer → answer + sources
│   └── app.py             runs everything as a chat
├── .env.example
├── requirements.txt
└── README.md
```

## Requirements

```
pypdf
langchain-core
langchain-text-splitters
langchain-huggingface
sentence-transformers
langchain-anthropic
python-dotenv
```

These are installed from `requirements.txt` in Setup step 3.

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

## Run

```bash
python src/app.py --rebuild       # first run, or after changing documents
python src/app.py                 # later runs reuse the saved index
```

Type a question, or `quit` to exit. Before each answer, the app shows the 4 chunks it retrieved; after the answer, the sources it cited.

The first run downloads the embedding model (about 90 MB).

## Each file, and how to run it on its own

Every file has a small test block, so you can run each step by itself (from the project folder):

| File | What it does | Try it |
|---|---|---|
| `loader.py` | Reads every file in `docs/`. PDFs become one document per page (for page citations); `.txt`/`.md` become one document. Lists skipped files with a reason (unsupported, unreadable, no text). | `python src/loader.py` |
| `chunker.py` | Splits documents into ~800-character chunks with 150 characters of overlap, and records file, page and line number for each chunk. | `python src/chunker.py` |
| `embedder.py` | Loads `all-MiniLM-L6-v2`, which turns text into 384-number vectors that capture meaning. The demo ranks sentences by similarity to a question. | `python src/embedder.py` |
| `vector_store.py` | Embeds and stores each chunk with its text and metadata; saves to and loads from `vector_store.json`. | `python src/vector_store.py` |
| `retriever.py` | Embeds a question and returns the 4 most similar chunks with similarity scores. | `python src/retriever.py "your question"` |
| `prompt_builder.py` | Builds the messages for Claude: grounding rules, the numbered chunks, and the question. Prints the full prompt without calling the API. | `python src/prompt_builder.py "your question"` |
| `generator.py` | Sends the prompt to Claude and returns the answer plus token counts. Needs `ANTHROPIC_API_KEY`. | `python src/generator.py "your question"` |
| `formatter.py` | Lists the retrieved chunks, and maps citations like `[1]` back to file and page/line. Its demo uses sample data. | `python src/formatter.py` |
| `app.py` | Builds or loads the index, then runs the chat loop: retrieve → prompt → generate → format. | `python src/app.py` |

## Settings you can tune

| Setting | File | Default | Effect |
|---|---|---|---|
| `chunk_size` / `chunk_overlap` | `chunker.py` | 800 / 150 | Smaller: precise matches, less context. Larger: more context, blurrier matches |
| `TOP_K` | `app.py` | 4 | More chunks: less chance of missing the answer, more noise and cost |
| `MODEL_NAME` | `embedder.py` | all-MiniLM-L6-v2 | A larger model usually retrieves better but is slower |
| `min_score` | `retriever.py` | off | Drops weak matches, making "I don't know" more reliable |
| `SYSTEM_RULES` | `prompt_builder.py` | 4 rules | Controls grounding, citations and answer length |
| `MODEL_NAME` | `generator.py` | claude-haiku-5-5 | A stronger model follows the rules better and costs more |

Run `python src/app.py --rebuild` after changing chunking or the embedding model.

## Troubleshooting

| Error | Cause and fix |
|---|---|
| `externally-managed-environment` | You're installing into the system Python. Create and activate the venv (Setup step 2). |
| `ModuleNotFoundError` | The venv isn't active. Run `source venv/bin/activate`. |
| `Illegal header value b'Bearer '` | The API key is empty: `.env` is missing, in the wrong folder, or not named exactly `.env`. |
| `401 invalid x-api-key` | The key is wrong or expired. Create a new one in the Anthropic Console. |
| Answers about old documents | The saved index is out of date. Run with `--rebuild`. |
| A file shows under "Skipped" | Unsupported type, or a scanned PDF with no text layer (needs OCR). |

## Limitations

This is a learning project, not a production system. It has no conversation memory, no access control, no incremental indexing, and keeps the index in a JSON file. A production version would add permission-aware retrieval, a vector database, hybrid search with re-ranking, an evaluation test set, and monitoring.
