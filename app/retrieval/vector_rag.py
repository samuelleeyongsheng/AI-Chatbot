"""Strategy B: Vector RAG with Gemini embeddings + FAISS semantic search.

Markdown files -> chunks -> Gemini embeddings -> FAISS (.kb/faiss_index/) -> Hits.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import faiss
import numpy as np

from .. import config
from ..markdown_utils import parse_docs_dir
from .base import Hit, Section

_EMBED_BATCH = 100


def _chunk_section(section: Section, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split a section's text into overlapping character windows."""
    text = section.content.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


class VectorRAGRetriever:
    name = "vector_rag"

    def __init__(self) -> None:
        self._index = None  # faiss.IndexFlatIP
        self._chunks: list[dict] = []  # [{text, citation, heading, file}]
        self._dim: int | None = None

    # -- embeddings --------------------------------------------------------
    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google import genai
        from google.genai import types

        if not config.has_api_key():
            raise RuntimeError("GOOGLE_API_KEY is required for Vector RAG embeddings.")
        client = genai.Client(api_key=config.GOOGLE_API_KEY)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH):
            batch = texts[start : start + _EMBED_BATCH]
            result = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(e.values for e in result.embeddings)

        arr = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(arr)  # cosine similarity via inner product
        return arr

    # -- build / persist ---------------------------------------------------
    def build(self, docs_dir=config.DOCS_DIR) -> dict:
        sections = parse_docs_dir(docs_dir)
        chunks: list[dict] = []
        for section in sections:
            for piece in _chunk_section(section):
                chunks.append(
                    {
                        "text": piece,
                        "citation": section.citation,
                        "heading": section.heading,
                        "file": section.file,
                    }
                )

        stats = {
            "files_indexed": len({s.file for s in sections}),
            "sections_indexed": len(sections),
            "chunks_indexed": len(chunks),
        }
        if not chunks:
            self._index, self._chunks = None, []
            return stats

        vectors = self._embed([c["text"] for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        self._dim = int(vectors.shape[1])
        index = faiss.IndexFlatIP(self._dim)
        index.add(vectors)
        self._index = index
        self._chunks = chunks
        self._persist()
        return stats

    def _persist(self) -> None:
        config.FAISS_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(config.FAISS_INDEX_FILE))
        meta = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "embedding_model": config.EMBEDDING_MODEL,
            "dim": self._dim,
            "count": len(self._chunks),
            "chunks": self._chunks,
        }
        config.FAISS_META_FILE.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # -- load --------------------------------------------------------------
    def load(self) -> bool:
        if not (config.FAISS_INDEX_FILE.exists() and config.FAISS_META_FILE.exists()):
            return False
        meta = json.loads(config.FAISS_META_FILE.read_text(encoding="utf-8"))
        self._chunks = meta.get("chunks", [])
        self._dim = meta.get("dim")
        self._index = faiss.read_index(str(config.FAISS_INDEX_FILE))
        return bool(self._chunks)

    def is_ready(self) -> bool:
        return self._index is not None and bool(self._chunks)

    # -- search ------------------------------------------------------------
    def search(self, query: str, top_k: int = config.TOP_K) -> list[Hit]:
        if not self.is_ready():
            return []
        query_vec = self._embed([query], task_type="RETRIEVAL_QUERY")
        scores, idxs = self._index.search(query_vec, min(top_k, len(self._chunks)))
        hits: list[Hit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or float(score) < config.VECTOR_MIN_SCORE:
                continue
            chunk = self._chunks[int(idx)]
            hits.append(
                Hit(
                    citation=chunk["citation"],
                    heading=chunk["heading"],
                    file=chunk["file"],
                    score=round(float(score), 4),
                    text=chunk["text"],
                )
            )
        return hits
