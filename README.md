# Fraud Docs RAG — Retrieval over Fraud & AML Guidance

**Status:** Scaffold built — runnable · **Roadmap stage:** Intermediate (Project P3)
Part of the [ML / AI Engineer Roadmap](https://github.com/NanaAkwasiAbayieBoateng/ai-ml-engineer-roadmap) — full plan in the roadmap's [P3 deep-dive](https://github.com/NanaAkwasiAbayieBoateng/ai-ml-engineer-roadmap/blob/main/projects/p3-rag-application.md).

A retrieval-augmented generation app over fraud/AML documents, with measured retrieval quality. The evaluation report is a first-class deliverable. All LLM work runs locally on [Ollama](https://ollama.com) — free and open source, no API keys: chat model `llama3.2:3b` (fits comfortably on 8 GB laptops; set `OLLAMA_MODEL=llama3.1:8b` on machines with more RAM), embedding model `nomic-embed-text` (both configurable via `OLLAMA_MODEL` / `OLLAMA_EMBED_MODEL`).

Ships with seven short sample documents (`data/sample_docs/`: APP scams, money mules, card-not-present fraud, phishing/smishing, account takeover, crypto & investment scams, plus a chargeback reason-code table as a CSV) and a 33-question eval set (`data/eval_set.json`) — 29 questions mapped to their source document plus 4 off-topic refusal cases — so it runs out of the box.

📖 New here? Read [BLOG_POST.md](BLOG_POST.md) — a file-by-file walkthrough of the whole project.

## Run commands

Run these in order from the repo root:

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (runtime only; the Docker image uses this file too)
pip install -r requirements.txt

# 3. Pull the Ollama models (Ollama must be installed and running)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 4. Build the index from the sample documents
python -m rag_app.ingest --docs data/sample_docs --out data/index.json

# 5. Serve the API
uvicorn rag_app.main:app --port 8000

# 6. Compare chunking x fusion strategies on the eval set (writes reports/eval_report.md)
python scripts/run_eval.py

# 7. Run the tests (no Ollama or network needed — they use a fake client)
pip install -r requirements-dev.txt
pytest -q
```

Then ask a question — in the browser, open **http://localhost:8000/**
for the upload-and-ask UI (upload a document, then ask questions about
it), or from the command line:

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How are money mules recruited?"}'
```

Retrieval only, no LLM call — for debugging ranking (add
`"source": "money_mules.md"` to either endpoint to restrict it to one
document):

```bash
curl -s -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"question": "How are money mules recruited?", "k": 3}'
```

Every `/ask` is appended to a JSONL query log (`logs/queries.jsonl` by
default; set `RAG_QUERY_LOG` to move it, or to an empty value to
disable) with its best score and whether it was refused — the data for
tuning the refusal threshold.

**No Ollama?** The whole flow also runs offline with deterministic fake
embeddings — useful for CI and a first look:

```bash
python -m rag_app.ingest --fake
RAG_FAKE_LLM=1 uvicorn rag_app.main:app --port 8000
```

## Run with Docker

No local Python or Ollama install needed — the compose stack runs both:

```bash
docker compose up --build
```

First run pulls the two Ollama models (~2.3 GB total with the default
`llama3.2:3b` + `nomic-embed-text`) via a one-shot `ollama-pull`
service; the app waits for it, then serves at http://localhost:8000
(`GET /health`, `POST /ask`). The `ollama` service sets
`OLLAMA_MAX_LOADED_MODELS=1` so the embedding and chat models don't
exhaust Docker Desktop's VM memory limit simultaneously, and both
`ollama-pull` and `app` honour `OLLAMA_MODEL` / `OLLAMA_EMBED_MODEL`
from your shell or `.env` (for example `OLLAMA_MODEL=llama3.1:8b` on
machines with >= 16 GB RAM). On that first start the app also builds
its search index from the sample docs (a fresh clone has none —
`data/index.json` is generated, not committed). Models persist in a
named volume, so later runs start fast. `docker compose down` stops
the stack (add `-v` to also delete the downloaded models).

App image only, against an Ollama already running on your machine:

```bash
docker build -t fraud-docs-rag .
docker run --rm -p 8000:8000 -e OLLAMA_HOST=http://host.docker.internal:11434 fraud-docs-rag
```

## How it works

- `rag_app/ollama_client.py` — Ollama HTTP client (chat + embed, default `llama3.2:3b` + `nomic-embed-text`), `OllamaError` translation for transport/API failures (with an OOM hint when Ollama reports `signal: killed`), and a deterministic `FakeOllamaClient` for tests/offline runs.
- `rag_app/chunking.py` — three chunking strategies: `fixed_size` (sliding window with overlap), `recursive` (paragraph/sentence aware), `structure_aware` (one chunk per heading section).
- `rag_app/index.py` — hybrid index: numpy cosine vector store + BM25 (`rank_bm25`), two fusion strategies (linear score fusion, or Reciprocal Rank Fusion with `fusion="rrf"`), optional per-document filtering, and two persistence backends behind `save_to`/`load_from` — one JSON file, or SQLite when the path ends in `.db`/`.sqlite`.
- `rag_app/documents.py` — format extraction: `.md`, `.txt`, `.pdf` (including AES-encrypted PDFs with no user password via `cryptography`), `.docx`, `.xlsx`, `.csv` normalised to text (tables become `header: value` lines; PDFs and spreadsheets keep `##` headings for the structure-aware chunker). Legacy `.doc`/`.xls` are not supported.
- `rag_app/ingest.py` — loads every supported document in a folder (a file that fails to parse is skipped with a warning), chunks, embeds, saves the index (JSON or SQLite, by output suffix).
- `rag_app/rerank.py` — optional second-stage reranker (`RAG_RERANK=1`): re-scores the top candidates by query-term coverage before they reach the prompt. A cross-encoder slots in behind the same interface.
- `rag_app/evaluate.py` — recall@k, MRR, and refusal accuracy against the eval set.
- `rag_app/main.py` — FastAPI app: `GET /` (browser UI), `GET /health`, `POST /ask`, `POST /search`, `POST /upload`. Answers only from retrieved passages, returns citations, refuses when the top hit's cosine similarity is below `RAG_REFUSAL_THRESHOLD` (default 0.25), logs every question to the query log, and surfaces upstream Ollama failures as `502` JSON errors with `detail`.
- `rag_app/templates/index.html` + `rag_app/static/` — the browser UI served at `GET /`, structured the production way: a Jinja2 template, with CSS (`styles.css`) and JS (`app.js`) as static files mounted at `/static`. Upload a document (drag-and-drop or file picker), ask questions about it, and scroll a history section that keeps every question, answer, and citation from the session (client-side only; the durable record is the server query log).
- `POST /upload` — accepts one document in any supported format (`.md`, `.txt`, `.pdf`, `.docx`, `.xlsx`, `.csv`, up to `RAG_UPLOAD_MAX_MB`, default 10), extracts and chunks its text (`structure_aware`), embeds it, and adds it to the live index under the file's name. From then on it is searchable like any corpus document; the UI asks with `source` set to the upload by default, so answers come from your document alone (a checkbox widens to all documents).

Configuration is via environment variables — see `.env.example`
(`OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`, `RAG_INDEX_PATH`,
`RAG_TOP_K`, `RAG_REFUSAL_THRESHOLD`, `RAG_FUSION`, `RAG_RERANK`,
`RAG_QUERY_LOG`, `RAG_UPLOAD_MAX_MB`, `RAG_FAKE_LLM`).

CI (`.github/workflows/ci.yml`) runs the tests, the offline eval, and a
Docker build + container smoke test on every push.

## Plan

1. **Corpus:** a few hundred public fraud/AML guidance documents; define the 5–10 question types the app must answer.
2. **Ingestion:** parse PDFs/HTML to clean text, dedupe, keep metadata (title, source, date) for citations and filtering. *(Scaffold: PDF, Word, Excel, CSV, Markdown, and text all parse to text via `rag_app/documents.py`; HTML and dedupe are next.)*
3. **Chunking experiment:** fixed-size with overlap vs recursive vs structure-aware — compared, not guessed. *(Scaffold: all three implemented and compared in `reports/eval_report.md`.)*
4. **Index:** embeddings with metadata alongside each vector. *(Scaffold: local numpy store + BM25 instead of pgvector/Qdrant — the `HybridIndex` class is the swap-in point when the corpus outgrows memory.)*
5. **Evaluation set first:** 30–50 questions with known source passages; recall@k and MRR before any tuning. *(Scaffold: 33 questions including refusal cases; grow with the real corpus.)*
6. **Retrieval:** vector-only baseline → hybrid search (BM25 + vector) → reranker, re-measuring after each change. *(Scaffold: hybrid done with linear and RRF fusion compared in the eval report; a lexical reranker is implemented behind a swap-in interface — a cross-encoder is the production upgrade.)*
7. **Generation:** answers only from retrieved passages, with citations and explicit refusal when evidence is missing. *(Done in the scaffold.)*
8. **Serving:** FastAPI + a minimal UI, deployed; index/model versions visible. *(Scaffold: FastAPI + `/health` reporting models and index size; the upload-and-ask UI is served at `GET /`; hosted deployment next.)*
9. **Monitoring:** log low-confidence and refused queries; weekly sampling with an LLM judge. *(Scaffold: the JSONL query log is in; the LLM-judge sampling is next.)*

## Done when

A live URL plus a written eval report comparing chunking and retrieval variants with numbers.

## Stack

Python · FastAPI · Ollama (llama3.2:3b + nomic-embed-text) · numpy · rank_bm25 · pypdf · python-docx · openpyxl · python-multipart · Docker · GitHub Actions CI
