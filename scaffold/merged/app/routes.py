from fastapi import APIRouter, HTTPException

# Import the two existing apps unchanged and dispatch to them by mode. This keeps
# a single source of truth — the BM25 and FAISS implementations are not copied.
from markdown_kb.app import indexer as md_indexer, retrieval as md_retrieval
from vector_rag.app import indexer as vec_indexer, retrieval as vec_retrieval

from .schemas import ChatRequest, ChatResponse, IndexRequest, IndexResponse

router = APIRouter()

# mode -> (indexer module, retrieval module)
BACKENDS = {
    "markdown": (md_indexer, md_retrieval),
    "vector": (vec_indexer, vec_retrieval),
}


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/index", response_model=IndexResponse)
def index_docs(req: IndexRequest):
    indexer, _ = BACKENDS[req.mode]
    try:
        files_count, sections_count = indexer.build_index()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return IndexResponse(
        files_indexed=files_count,
        sections_indexed=sections_count,
        mode=req.mode,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    _, retrieval = BACKENDS[req.mode]
    return retrieval.query(req.query)
