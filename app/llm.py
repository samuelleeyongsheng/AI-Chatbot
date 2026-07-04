"""Gemini answer generation with grounding + citation rules (sync + streaming)."""
from __future__ import annotations

import os
from typing import Iterator

from . import config
from .retrieval.base import Hit
from google.genai import types
from google import genai

_SYSTEM = (
    "You are a knowledge-base assistant. Answer the user's question using ONLY the information in the provided CONTEXT. "
    "context sections below. Each section is labeled with its source citation in the form "
    "`filename#heading`.\n\n"
    "Rules:\n"
    "- Use only facts found in the context. Do not use outside knowledge.\n"
    "- Cite the exact source id(s) you used, copied verbatim from the [Source: ...] tags,"
    "e.g. (refund_policy.md#refund-timeline). Never invent, shorten, or alter a source id."
    "- If the context does not contain enough information to answer, reply with EXACTLY:\n"
    f'  "{config.CANNOT_CONFIRM}"\n'
    "- Keep the answer concise and grounded."
)


def build_prompt(query: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] Source: {h.citation}\n{h.text}" for i, h in enumerate(hits, 1)]
    context = "\n\n".join(blocks)
    return f"{_SYSTEM}\n\n=== CONTEXT ===\n{context}\n\n=== QUESTION ===\n{query}\n\n=== ANSWER ==="


_client = None


def get_client():
    global _client
    if _client is None:
        if not config.has_api_key():
            raise RuntimeError("GOOGLE_API_KEY is required for answer generation.")

        _client = genai.Client(
            api_key=config.GOOGLE_API_KEY,
            http_options=types.HttpOptions(
                timeout=30_000,
                retryOptions=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _client


def generate_answer(query: str, hits: list[Hit]) -> str:
    """Non-streaming answer. Short-circuits to cannot-confirm when there are no hits."""
    if not hits:
        return config.CANNOT_CONFIRM
    response = get_client().models.generate_content(
        model=config.GEMINI_MODEL, contents=build_prompt(query, hits)
    )
    try:
        text = (response.text or "").strip()
    except Exception:  # response blocked / no candidates
        text = ""
    return text or config.CANNOT_CONFIRM


def stream_answer(query: str, hits: list[Hit]) -> Iterator[str]:
    """Yield answer text incrementally, with a safe fallback when streaming fails."""
    if not hits:
        yield config.CANNOT_CONFIRM
        return

    try:
        stream = get_client().models.generate_content_stream(
            model=config.GEMINI_MODEL, contents=build_prompt(query, hits)
        )
    except Exception:
        yield generate_answer(query, hits)
        return

    try:
        for chunk in stream:
            try:
                text = chunk.text
            except Exception:
                text = None
            if text:
                yield text
    except Exception:
        yield generate_answer(query, hits)
