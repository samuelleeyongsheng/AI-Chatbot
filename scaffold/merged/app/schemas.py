from typing import Literal

from pydantic import BaseModel

# Two retrieval backends share the same request/response shape; only `mode`
# decides which one handles the call.
Mode = Literal["markdown", "vector"]


class IndexRequest(BaseModel):
    mode: Mode = "markdown"


class IndexResponse(BaseModel):
    files_indexed: int
    sections_indexed: int
    mode: Mode


class ChatRequest(BaseModel):
    query: str
    mode: Mode = "markdown"


class SourceInfo(BaseModel):
    source: str
    heading: str
    score: float
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
