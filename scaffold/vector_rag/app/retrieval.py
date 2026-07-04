import os

from langchain.schema import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from . import indexer


SYSTEM_PROMPT = """
You are a knowledge base Q&A assistant for a customer support team.

Answer the user's QUESTION using ONLY the information in the provided CONTEXT.
Each chunk in the CONTEXT is preceded by a tag of the form [Source: filename#heading].

Rules:
- Rely strictly on the CONTEXT. Never use outside knowledge, assumptions, or guesses.
- Cite the exact source id(s) you used, copied verbatim from the [Source: ...] tags,
  e.g. (refund_policy.md#refund-timeline). Never invent, shorten, or alter a source id.
- If the CONTEXT does not contain enough information to answer, reply with exactly:
  "I cannot confirm from the knowledge base." and cite nothing.
- Be concise and factual. Do not speculate beyond what the CONTEXT states.
"""

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            timeout=20,
            max_retries=1,
        )
    return _llm


def build_prompt(query: str, ranked_chunks: list) -> str:
    # Assemble the retrieved chunks into a CONTEXT block, each tagged with its
    # source id so the model can cite it. The retrieval score is intentionally
    # left out of the prompt — it is for debugging, not for the LLM to reason on.
    blocks = [
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc, _score in ranked_chunks
    ]
    context = "\n\n---\n\n".join(blocks) if blocks else "(no context)"
    return f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"


def query(question: str) -> dict:
    if indexer.vectorstore is None:
        return {
            "answer": "The knowledge base has not been indexed yet. Call POST /index first.",
            "sources": [],
        }

    ranked_chunks = indexer.search(question, k=3)
    if not ranked_chunks:
        return {
            "answer": "I cannot confirm from the knowledge base.",
            "sources": [],
        }

    response = get_llm().invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_prompt(question, ranked_chunks)),
    ])

    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "heading": doc.metadata.get("heading", "unknown"),
            "score": round(float(score), 3),
            "content": doc.page_content[:240],
        }
        for doc, score in ranked_chunks
    ]

    return {
        "answer": response.content,
        "sources": sources,
    }
