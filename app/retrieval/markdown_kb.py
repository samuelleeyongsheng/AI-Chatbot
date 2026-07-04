"""Strategy A: Markdown KB with BM25 keyword search over heading sections.

Markdown files -> heading sections -> .kb/index.json -> BM25 keyword search -> Hits.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from rank_bm25 import BM25Okapi

from .. import config
from ..markdown_utils import parse_docs_dir
from .base import Hit, Section

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_token(tok: str) -> str:
    """Light plural/verb folding so 'refunds' matches 'refund' and 'takes' matches 'take'."""
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [_normalize_token(t) for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]


class MarkdownKBRetriever:
    name = "markdown_kb"

    def __init__(self) -> None:
        self._sections: list[Section] = []
        self._bm25: BM25Okapi | None = None

    # -- build / persist ---------------------------------------------------
    def build(self, docs_dir=config.DOCS_DIR) -> dict:
        self._sections = parse_docs_dir(docs_dir)
        self._fit_bm25()
        self._persist(docs_dir)
        return {
            "files_indexed": len({s.file for s in self._sections}),
            "sections_indexed": len(self._sections),
        }

    def _fit_bm25(self) -> None:
        if not self._sections:
            self._bm25 = None
            return
        # Index heading + content so heading words ("timeline") are searchable too.
        corpus = [tokenize(f"{s.heading}\n{s.content}") or ["__empty__"] for s in self._sections]
        self._bm25 = BM25Okapi(corpus)

    def _persist(self, docs_dir) -> None:
        config.KB_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "docs_dir": str(docs_dir),
            "files_indexed": len({s.file for s in self._sections}),
            "sections_indexed": len(self._sections),
            "sections": [s.to_dict() for s in self._sections],
        }
        config.INDEX_JSON.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # -- load --------------------------------------------------------------
    def load(self) -> bool:
        if not config.INDEX_JSON.exists():
            return False
        payload = json.loads(config.INDEX_JSON.read_text(encoding="utf-8"))
        self._sections = [Section.from_dict(d) for d in payload.get("sections", [])]
        self._fit_bm25()
        return bool(self._sections)

    def is_ready(self) -> bool:
        return self._bm25 is not None and bool(self._sections)

    # -- search ------------------------------------------------------------
    def search(self, query: str, top_k: int = config.TOP_K) -> list[Hit]:
        if not self.is_ready():
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[Hit] = []
        for i in ranked[:top_k]:
            score = float(scores[i])
            if score < config.BM25_MIN_SCORE:
                continue
            section = self._sections[i]
            hits.append(
                Hit(
                    citation=section.citation,
                    heading=section.heading,
                    file=section.file,
                    score=round(score, 4),
                    text=section.content,
                )
            )
        return hits
