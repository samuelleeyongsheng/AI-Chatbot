import sys
from pathlib import Path

# Make the sibling apps (markdown_kb, vector_rag) importable as packages no
# matter how the server is launched, by putting scaffold/ on the import path.
SCAFFOLD_DIR = Path(__file__).resolve().parents[2]
if str(SCAFFOLD_DIR) not in sys.path:
    sys.path.insert(0, str(SCAFFOLD_DIR))

from dotenv import load_dotenv

# Load the merged app's own .env (the GOOGLE_API_KEY both backends need).
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from fastapi import FastAPI
from fastapi.responses import FileResponse

from markdown_kb.app import indexer as md_indexer
from vector_rag.app import indexer as vec_indexer

from .routes import router

app = FastAPI(title="Unified Knowledge Base Q&A Bot")
app.include_router(router)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/")
def home():
    # Serve the single-page chat UI with the markdown/vector mode toggle.
    return FileResponse(STATIC_DIR / "index.html")


@app.on_event("startup")
def load_persisted_indexes():
    # Both indexes persist to separate .kb/ subpaths, so they can coexist and
    # are reloaded independently. A missing/incompatible one is skipped, not fatal.
    try:
        md_indexer.load_index_json()
    except Exception as exc:
        print(f"[merged] markdown index load skipped: {exc}", flush=True)
    try:
        vec_indexer.load_vector_index()
    except Exception as exc:
        print(f"[merged] vector index load skipped: {exc}", flush=True)
