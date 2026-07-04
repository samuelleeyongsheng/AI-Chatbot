"""Pydantic request/response models for the API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Mode = Literal["markdown_kb", "vector_rag"]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question.")
    mode: Optional[Mode] = Field(
        None, description="Retrieval strategy; defaults to DEFAULT_MODE when omitted."
    )
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Override the number of sections.")


class Source(BaseModel):
    citation: str  # "filename#heading"
    heading: str
    file: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    mode: Mode
    grounded: bool


class IndexResponse(BaseModel):
    files_indexed: int
    sections_indexed: int
    chunks_indexed: int
    vector_index_built: bool
    note: Optional[str] = None


class ImportResponse(BaseModel):
    files_imported: int
    files: list[str]
    reindexed: bool
    note: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
