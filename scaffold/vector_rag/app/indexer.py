import json
import os
import re
import shutil
from pathlib import Path

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings


DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"
INDEX_DIR = Path(__file__).resolve().parents[3] / ".kb" / "faiss_index"
EMBEDDING_MODEL = "models/gemini-embedding-001"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# Chunking parameters for traditional RAG. chunk_size keeps each chunk focused
# enough to stay on a single topic; chunk_overlap carries a little context
# across boundaries so a fact is not cut in half; separators prefer Markdown
# structure (paragraphs, then lines, then sentences) before breaking on words.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", ". ", " "],
)

vectorstore: FAISS | None = None
_embeddings = None
files_indexed = 0
sections_indexed = 0


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def get_embeddings():
    global _embeddings
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set in the server environment")
    if _embeddings is None:
        _embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
    return _embeddings


def load_markdown_sections(path: Path) -> list[Document]:
    # Parse one Markdown file into heading-level Document records, preserving the
    # "filename#heading" source id so answers can cite exactly where a fact came
    # from. heading_path (the breadcrumb) is folded into page_content so the
    # embedding captures the section's context, not just its body.
    file = path.name
    docs: list[Document] = []

    lines = path.read_text(encoding="utf-8").splitlines()

    # Stack tracks the current heading hierarchy: [(level, heading_text), ...]
    heading_stack: list[tuple[int, str]] = []
    current_heading: str | None = None
    current_content_lines: list[str] = []

    def flush() -> None:
        if current_heading is None:
            return
        content = "\n".join(current_content_lines).strip()
        if not content:
            return  # skip headings with no body of their own (e.g. the H1 title)
        heading_path = [h for _, h in heading_stack]
        breadcrumb = " > ".join(heading_path)
        docs.append(Document(
            page_content=f"{breadcrumb}\n\n{content}",
            metadata={
                "source": f"{file}#{slugify(current_heading)}",
                "file": file,
                "heading": current_heading,
                "heading_path": heading_path,
            },
        ))

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))   # number of '#' chars
            heading_text = m.group(2)
            # Pop headings at the same level or deeper, then push this one
            heading_stack = [(l, h) for l, h in heading_stack if l < level]
            heading_stack.append((level, heading_text))
            current_heading = heading_text
            current_content_lines = []
        elif current_heading is not None:
            current_content_lines.append(line)

    flush()
    return docs


def build_index(docs_dir: Path = DOCS_DIR) -> tuple[int, int]:
    global vectorstore, files_indexed, sections_indexed

    # Load every Markdown file into heading-level Documents, then split those
    # into embeddable chunks and build a FAISS index from them.
    section_docs: list[Document] = []
    for md_file in sorted(docs_dir.glob("*.md")):
        section_docs.extend(load_markdown_sections(md_file))

    files_indexed = len({doc.metadata["file"] for doc in section_docs})

    if not section_docs:
        vectorstore = None
        sections_indexed = 0
        save_vector_index()
        return files_indexed, sections_indexed

    chunks = splitter.split_documents(section_docs)
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    sections_indexed = len(chunks)
    save_vector_index()
    return files_indexed, sections_indexed


def save_vector_index(index_dir: Path = INDEX_DIR) -> None:
    # Persist the FAISS index so a restart can reload it without re-embedding.
    if vectorstore is None:
        # Nothing to persist: drop any stale index left over from a prior build.
        if index_dir.exists():
            shutil.rmtree(index_dir, ignore_errors=True)
        return

    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))

    # metadata.json records the embedding model so load can detect a mismatch,
    # and the counts so they survive a reload without rebuilding.
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "files_indexed": files_indexed,
        "sections_indexed": sections_indexed,
    }
    (index_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def load_vector_index(index_dir: Path = INDEX_DIR) -> tuple[int, int]:
    # Reload a previously persisted FAISS index on server startup, if one exists.
    global vectorstore, files_indexed, sections_indexed

    if not ((index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()):
        return 0, 0

    metadata = {}
    metadata_file = index_dir / "metadata.json"
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    # If the persisted index was built with a different embedding model, its
    # vectors are not comparable to fresh query embeddings — refuse to load it.
    persisted_model = metadata.get("embedding_model")
    if persisted_model and persisted_model != EMBEDDING_MODEL:
        raise RuntimeError(
            f"Persisted index uses embedding model '{persisted_model}', "
            f"but this server is configured for '{EMBEDDING_MODEL}'. Re-run POST /index."
        )

    # allow_dangerous_deserialization unpickles the docstore. It is safe here
    # only because this index is produced and consumed solely by this local app.
    vectorstore = FAISS.load_local(
        str(index_dir),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    files_indexed = int(metadata.get("files_indexed", 0))
    sections_indexed = int(metadata.get("sections_indexed", 0))
    return files_indexed, sections_indexed


def search(query: str, k: int = 3) -> list[tuple[Document, float]]:
    if vectorstore is None:
        return []
    return vectorstore.similarity_search_with_score(query, k=k)
