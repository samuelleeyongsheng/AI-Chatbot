"""Shared data types used by both retrieval strategies."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable


@dataclass
class Section:
    """A heading-bounded section of a Markdown file.

    The citation ``filename#slug`` is how users trace an answer back to the original
    Markdown. ``level`` is the heading depth (1-6); ``0`` marks pre-heading preamble.
    """

    file: str
    heading: str
    slug: str
    level: int
    content: str

    @property
    def citation(self) -> str:
        return f"{self.file}#{self.slug}"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["citation"] = self.citation
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Section":
        return cls(
            file=data["file"],
            heading=data["heading"],
            slug=data["slug"],
            level=int(data.get("level", 0)),
            content=data["content"],
        )


@dataclass
class Hit:
    """A retrieved section (or chunk) with a relevance score."""

    citation: str
    heading: str
    file: str
    score: float
    text: str


@runtime_checkable
class Retriever(Protocol):
    """Common interface implemented by both strategies."""

    name: str

    def build(self, docs_dir) -> dict:
        """Build the index from ``docs_dir`` and persist it under ``.kb/``."""

    def load(self) -> bool:
        """Load a persisted index from disk. Returns False if none exists."""

    def is_ready(self) -> bool:
        """True when the retriever can answer queries."""

    def search(self, query: str, top_k: int) -> list[Hit]:
        """Return up to ``top_k`` hits above the strategy's score threshold."""
