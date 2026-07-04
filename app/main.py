"""FastAPI app: dual retrieval modes, SSE streaming, and multi-format import."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config, llm
from .importer import import_raw
from .retrieval.base import Hit
from .retrieval.markdown_kb import MarkdownKBRetriever
from .retrieval.vector_rag import VectorRAGRetriever
from .schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ImportResponse,
    IndexResponse,
    Source,
)

STATIC_DIR = config.BASE_DIR / "static"

# One long-lived retriever per strategy; indexes are loaded at startup.
RETRIEVERS = {
    "markdown_kb": MarkdownKBRetriever(),
    "vector_rag": VectorRAGRetriever(),
}

NOT_INDEXED_MSG = (
    "The knowledge base has not been indexed yet. Run POST /index first "
    "(or click 'Rebuild index' in the UI)."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load persisted indexes so the server answers after a restart without re-indexing.
    for retriever in RETRIEVERS.values():
        try:
            if retriever.load():
                print(f"[startup] loaded {retriever.name} index")
        except Exception as exc:  # a corrupt/missing index must not crash startup
            print(f"[startup] could not load {retriever.name}: {exc}")
    yield


app = FastAPI(title="Dual-Mode RAG Q&A Bot", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _resolve_mode(mode: str | None) -> str:
    if mode in RETRIEVERS:
        return mode
    return config.DEFAULT_MODE if config.DEFAULT_MODE in RETRIEVERS else "markdown_kb"


def _sources_from_hits(hits: list[Hit]) -> list[Source]:
    """De-duplicate hits by citation (vector chunks can share a section)."""
    seen: dict[str, Source] = {}
    for h in hits:
        if h.citation not in seen:
            seen[h.citation] = Source(
                citation=h.citation, heading=h.heading, file=h.file, score=h.score
            )
    return list(seen.values())


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/")
def index_page():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/index", response_model=IndexResponse)
def build_index() -> IndexResponse:
    """Build BOTH indexes so the UI can switch modes without re-indexing."""
    md_stats = RETRIEVERS["markdown_kb"].build()
    chunks_indexed = 0
    vector_built = False
    note = None

    if config.has_api_key():
        try:
            vec_stats = RETRIEVERS["vector_rag"].build()
            chunks_indexed = vec_stats["chunks_indexed"]
            vector_built = True
        except Exception as exc:
            note = f"Vector RAG index skipped: {exc}"
    else:
        note = "Vector RAG skipped: GOOGLE_API_KEY not set (Markdown KB still works)."

    return IndexResponse(
        files_indexed=md_stats["files_indexed"],
        sections_indexed=md_stats["sections_indexed"],
        chunks_indexed=chunks_indexed,
        vector_index_built=vector_built,
        note=note,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    mode = _resolve_mode(req.mode)
    retriever = RETRIEVERS[mode]
    top_k = req.top_k or config.TOP_K

    if not retriever.is_ready():
        return ChatResponse(answer=NOT_INDEXED_MSG, sources=[], mode=mode, grounded=False)

    hits = retriever.search(req.query, top_k)
    try:
        answer = llm.generate_answer(req.query, hits)
    except Exception as exc:  # e.g. missing GOOGLE_API_KEY or a transient API error
        return ChatResponse(
            answer=f"[answer generation unavailable: {exc}]",
            sources=_sources_from_hits(hits),
            mode=mode,
            grounded=False,
        )
    grounded = bool(hits) and answer.strip() != config.CANNOT_CONFIRM
    return ChatResponse(
        answer=answer, sources=_sources_from_hits(hits), mode=mode, grounded=grounded
    )


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE: emit selected sources first, then stream answer tokens, then a done event."""
    mode = _resolve_mode(req.mode)
    retriever = RETRIEVERS[mode]
    top_k = req.top_k or config.TOP_K

    def event_stream():
        if not retriever.is_ready():
            yield _sse("sources", {"sources": [], "mode": mode, "grounded": False})
            yield _sse("token", {"text": NOT_INDEXED_MSG})
            yield _sse("done", {"finish": "not_indexed"})
            return

        hits = retriever.search(req.query, top_k)
        sources = [s.model_dump() for s in _sources_from_hits(hits)]
        yield _sse("sources", {"sources": sources, "mode": mode, "grounded": bool(hits)})

        try:
            for piece in llm.stream_answer(req.query, hits):
                yield _sse("token", {"text": piece})
        except Exception as exc:
            yield _sse("token", {"text": f"\n[generation error: {exc}]"})

        yield _sse("done", {"finish": "stop"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/import", response_model=ImportResponse)
def import_files() -> ImportResponse:
    """Convert raw/* (PDF/Office/html/txt) to docs/*.md via markitdown, then re-index."""
    try:
        written = import_raw()
    except Exception as exc:
        return ImportResponse(files_imported=0, files=[], reindexed=False, note=f"Import failed: {exc}")

    if not written:
        return ImportResponse(
            files_imported=0,
            files=[],
            reindexed=False,
            note="No supported files in raw/. Add .pdf/.docx/.pptx/.xlsx/.html/.txt and retry.",
        )

    RETRIEVERS["markdown_kb"].build()
    note = None
    if config.has_api_key():
        try:
            RETRIEVERS["vector_rag"].build()
        except Exception as exc:
            note = f"Imported and Markdown KB rebuilt, but Vector RAG rebuild failed: {exc}"
    else:
        note = "Imported and Markdown KB rebuilt; Vector RAG skipped (no GOOGLE_API_KEY)."

    return ImportResponse(files_imported=len(written), files=written, reindexed=True, note=note)
