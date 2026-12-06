"""FastAPI app: GET /, GET /health, POST /ask, POST /search, POST /upload.

GET / serves the browser UI the production way: a Jinja2 template
(rag_app/templates/index.html) with its CSS and JS as static files
(rag_app/static/, mounted at /static). The page lets a user upload a
document, then ask questions about it. POST /upload extracts the text (the same
multi-format loaders as ingestion), chunks it, embeds it, and adds it
to the live index under the file's name — so an uploaded document is
questionable through /ask immediately, with source=<file name>
restricting answers to it. Uploads are capped by RAG_UPLOAD_MAX_MB
(default 10).

/ask answers strictly from retrieved passages, returns citations, and
refuses when the top hit's cosine similarity falls below a threshold —
an answer with no evidence behind it is worse than no answer. (The gate
uses the raw cosine, not the fused ranking score: fusion normalises the
best hit to the top of the scale by construction, so it cannot gate.)

/search is the retrieval-only twin of /ask: same ranking, no LLM call.
It exists for debugging — when an answer looks wrong, /search shows
whether retrieval or generation is at fault.

Every /ask is appended to a JSONL query log (RAG_QUERY_LOG) with its
best score and refusal outcome: the data you need to tune the refusal
threshold and to see what users ask that the corpus cannot answer.

Run:
    python -m rag_app.ingest            # build data/index.json first
    uvicorn rag_app.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

from rag_app.chunking import chunk_text
from rag_app.documents import SUPPORTED_SUFFIXES, extract_text
from rag_app.index import Chunk, HybridIndex
from rag_app.ollama_client import OllamaClient, OllamaError, make_client
from rag_app.rerank import LexicalReranker

_PACKAGE_DIR = Path(__file__).parent
TEMPLATES_DIR = _PACKAGE_DIR / "templates"
STATIC_DIR = _PACKAGE_DIR / "static"

DEFAULT_INDEX_PATH = "data/index.json"
DEFAULT_REFUSAL_THRESHOLD = 0.25
DEFAULT_TOP_K = 5
DEFAULT_FUSION = "linear"
DEFAULT_QUERY_LOG = "logs/queries.jsonl"
RERANK_FETCH_CAP = 20
DEFAULT_UPLOAD_MAX_MB = 10
UPLOAD_CHUNK_STRATEGY = "structure_aware"

REFUSAL_MESSAGE = (
    "I don't have guidance on that in the documents I can search. "
    "Try rephrasing, or ask about a topic covered by the fraud/AML guidance."
)

SYSTEM_PROMPT = (
    "You are a fraud-prevention assistant. Answer the question using ONLY "
    "the numbered passages provided. If the passages do not answer the "
    "question, say so plainly. Cite passages inline like [1] or [2]. "
    "Keep the answer concise and practical."
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = None  # restrict retrieval to one document

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class Citation(BaseModel):
    source: str
    chunk_index: int
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[Citation]
    best_score: float


class SearchRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = None

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class SearchHit(BaseModel):
    source: str
    chunk_index: int
    score: float
    vector_score: float
    bm25_score: float
    excerpt: str


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    best_score: float


class UploadResponse(BaseModel):
    source: str
    chunks: int
    characters: int


def _load_index(index_path: str | Path) -> HybridIndex:
    path = Path(index_path)
    if path.is_file():
        return HybridIndex.load_from(path)
    return HybridIndex()


def _append_query_log(log_path: str | Path | None, record: dict) -> None:
    """Append one JSONL record; logging must never break a request."""
    if not log_path:
        return
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


def create_app(
    client=None,
    index: HybridIndex | None = None,
    index_path: str | Path | None = None,
    refusal_threshold: float | None = None,
    fusion: str | None = None,
    rerank: bool | None = None,
    log_path: str | Path | None = None,
) -> FastAPI:
    client = client if client is not None else make_client()
    if index is None:
        index = _load_index(index_path or os.getenv("RAG_INDEX_PATH", DEFAULT_INDEX_PATH))
    threshold = (
        refusal_threshold
        if refusal_threshold is not None
        else float(os.getenv("RAG_REFUSAL_THRESHOLD", DEFAULT_REFUSAL_THRESHOLD))
    )
    try:
        top_k_default = int(os.getenv("RAG_TOP_K", DEFAULT_TOP_K))
        threshold = float(threshold)
        upload_max_mb = float(os.getenv("RAG_UPLOAD_MAX_MB", DEFAULT_UPLOAD_MAX_MB))
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid numeric RAG environment configuration") from exc
    if top_k_default <= 0 or top_k_default > 100:
        raise ValueError("RAG_TOP_K must be between 1 and 100")
    if not math.isfinite(threshold) or threshold < 0 or threshold > 1:
        raise ValueError("RAG_REFUSAL_THRESHOLD must be between 0 and 1")
    if not math.isfinite(upload_max_mb) or upload_max_mb <= 0:
        raise ValueError("RAG_UPLOAD_MAX_MB must be greater than zero")
    fusion = fusion or os.getenv("RAG_FUSION", DEFAULT_FUSION)
    if fusion not in ("linear", "rrf"):
        raise ValueError(f"unknown fusion strategy: {fusion!r}")
    rerank_enabled = (
        rerank if rerank is not None else os.getenv("RAG_RERANK", "0") == "1"
    )
    reranker = LexicalReranker() if rerank_enabled else None
    query_log = log_path if log_path is not None else os.getenv(
        "RAG_QUERY_LOG", DEFAULT_QUERY_LOG
    )
    upload_max_bytes = int(upload_max_mb * 1024 * 1024)

    app = FastAPI(title="Fraud Docs RAG", version="0.3.0")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.state.client = client
    app.state.index = index
    app.state.refusal_threshold = threshold
    app.state.fusion = fusion
    app.state.rerank = rerank_enabled

    def _embed_many(texts: list[str]):
        try:
            return client.embed(texts)
        except (OllamaError, httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    def _retrieve(question: str, k: int, source: str | None):
        try:
            embedding = client.embed_one(question)
        except (OllamaError, httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        sources = {source} if source else None
        return index.search(question, embedding, k=k, fusion=fusion, sources=sources)

    @app.get("/")
    def home(request: Request):
        return templates.TemplateResponse(request, "index.html")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "chat_model": getattr(client, "chat_model", "unknown"),
            "embed_model": getattr(client, "embed_model", "unknown"),
            "chunks": len(index),
            "sources": sorted({c.source for c in index.chunks}),
            "fusion": fusion,
            "rerank": rerank_enabled,
        }

    def _unique_source(filename: str) -> str:
        """File name, suffixed ' (2)', ' (3)', … if already indexed."""
        existing = {c.source for c in index.chunks}
        if filename not in existing:
            return filename
        path = Path(filename)
        if path.suffix and not filename.startswith("."):
            stem, suffix = path.stem, path.suffix
        else:
            stem, suffix = filename, ""
        n = 2
        while True:
            candidate = f"{stem} ({n}){suffix}" if suffix else f"{filename} ({n})"
            if candidate not in existing:
                return candidate
            n += 1

    @app.post("/upload", response_model=UploadResponse)
    async def upload(file: UploadFile = File(...)) -> UploadResponse:
        filename = Path((file.filename or "").replace("\\", "/")).name
        if not filename:
            raise HTTPException(status_code=400, detail="a filename is required")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"unsupported document format: {suffix or '(none)'} "
                    f"(supported: {', '.join(sorted(SUPPORTED_SUFFIXES))})"
                ),
            )
        data = bytearray()
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            if len(data) + len(chunk) > upload_max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"file is larger than the {upload_max_bytes // (1024 * 1024)} MB upload limit",
                )
            data.extend(chunk)
        if len(data) > upload_max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"file is larger than the {upload_max_bytes // (1024 * 1024)} MB upload limit",
            )
        # The extractors are path-based (they dispatch on the suffix and
        # the parser libraries want real files), so stage the bytes in a
        # temp file with the original name and remove it afterwards.
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / filename
            staged.write_bytes(data)
            try:
                text = extract_text(staged)
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"could not read {filename}: {exc}"
                ) from exc
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"no readable text in {filename} — if it is a scanned "
                    "document, note this app does not OCR images"
                ),
            )
        source = _unique_source(filename)
        pieces = chunk_text(text, strategy=UPLOAD_CHUNK_STRATEGY)
        if not pieces:
            raise HTTPException(
                status_code=400,
                detail=f"no usable text chunks could be created from {filename}",
            )
        chunks = [
            Chunk(text=piece, source=source, chunk_index=i,
                  metadata={"strategy": UPLOAD_CHUNK_STRATEGY, "origin": "upload"})
            for i, piece in enumerate(pieces)
        ]
        index.add(chunks, _embed_many([c.text for c in chunks]))
        return UploadResponse(source=source, chunks=len(chunks), characters=len(text))

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        k = request.k or top_k_default
        results = _retrieve(request.question, k, request.source)
        return SearchResponse(
            hits=[
                SearchHit(
                    source=r.chunk.source,
                    chunk_index=r.chunk.chunk_index,
                    score=round(r.score, 4),
                    vector_score=round(r.vector_score, 4),
                    bm25_score=round(r.bm25_score, 4),
                    excerpt=r.chunk.text[:200],
                )
                for r in results
            ],
            best_score=round(results[0].vector_score, 4) if results else 0.0,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        k = request.k or top_k_default
        fetch_k = min(max(k * 4, k), RERANK_FETCH_CAP) if reranker else k
        results = _retrieve(request.question, fetch_k, request.source)
        best_score = results[0].vector_score if results else 0.0

        if not results or best_score < threshold:
            _append_query_log(query_log, {
                "ts": datetime.now(timezone.utc).isoformat(),
                "question": request.question,
                "refused": True,
                "best_score": round(best_score, 4),
                "sources": [],
            })
            return AskResponse(
                answer=REFUSAL_MESSAGE,
                refused=True,
                citations=[],
                best_score=best_score,
            )

        if reranker:
            results = reranker.rerank(request.question, results, k)
        else:
            results = results[:k]

        passages = "\n\n".join(
            f"[{i + 1}] ({r.chunk.source}) {r.chunk.text}"
            for i, r in enumerate(results)
        )
        prompt = f"Passages:\n{passages}\n\nQuestion: {request.question}"
        try:
            answer = client.chat(prompt, system=SYSTEM_PROMPT)
        except (OllamaError, httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        citations = [
            Citation(
                source=r.chunk.source,
                chunk_index=r.chunk.chunk_index,
                score=round(r.score, 4),
                excerpt=r.chunk.text[:200],
            )
            for r in results
        ]
        _append_query_log(query_log, {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": request.question,
            "refused": False,
            "best_score": round(best_score, 4),
            "sources": sorted({c.source for c in citations}),
        })
        return AskResponse(
            answer=answer, refused=False, citations=citations, best_score=best_score
        )

    return app


app = create_app()
