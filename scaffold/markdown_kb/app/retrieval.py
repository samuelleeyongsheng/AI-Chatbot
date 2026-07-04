import os

from langchain.schema import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from . import indexer


SYSTEM_PROMPT = """
You are a knowledge base Q&A assistant. Answer the user's question using ONLY the CONTEXT provided below.

Rules:
1. Use ONLY the information in the CONTEXT. Do not draw on outside knowledge.
2. Every factual claim must be backed by a citation. Cite sources using EXACTLY the source ID shown as [Source: filename#heading] in the CONTEXT.
3. If the CONTEXT does not contain sufficient information to answer the question, respond with: "I cannot confirm from the knowledge base."
4. Never guess, speculate, or infer beyond what the CONTEXT explicitly states.
5. If multiple sources are relevant, cite all of them.
6. Keep answers concise and grounded in the cited sections.
"""

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            timeout=20,
            max_retries=1,
        )
    return _llm


def build_prompt(query: str, ranked_sections: list) -> str:
    # Build the prompt by placing top-ranked Markdown sections as CONTEXT before the QUESTION.
    # Each section is prefixed with [Source: filename#heading] and its heading breadcrumb
    # so the LLM can cite sources accurately and understand document structure.
    context_blocks = []
    for section, _ in ranked_sections:
        breadcrumb = " > ".join(section.heading_path)
        context_blocks.append(
            f"[Source: {section.id}]\n"
            f"Section: {breadcrumb}\n\n"
            f"{section.content}"
        )

    context = "\n\n---\n\n".join(context_blocks)
    return f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"


def query(question: str) -> dict:
    # has /index been called?
    if not indexer.sections:
        return {
            "answer": "The knowledge base has not been indexed yet. Call POST /index first.",
            "sources": [],
        }

    ranked_sections = indexer.search(question, k=3)
    # BM25 found zero matches, return not confirm
    if not ranked_sections:
        return {
            "answer": "I cannot confirm from the knowledge base.",
            "sources": [],
        }

    response = get_llm().invoke([
        # Rules for LLM
        SystemMessage(content=SYSTEM_PROMPT),
        # context + question
        HumanMessage(content=build_prompt(question, ranked_sections)),
    ])

    # Sources including filename, heading_path, score, and content snippet for each top section
    sources = [
        {
            "source": section.id,
            "heading": " > ".join(section.heading_path),
            "score": round(score, 3),
            "content": section.content[:240],
        }
        for section, score in ranked_sections
    ]

    return {
        "answer": response.content,
        "sources": sources,
    }
