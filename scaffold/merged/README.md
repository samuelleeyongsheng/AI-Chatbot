# Unified Knowledge Base Q&A Bot

One UI and one API that wrap **both** retrieval strategies. Pick the backend per
request with a `mode` field:

- `markdown` — BM25 keyword retrieval over Markdown sections (`markdown_kb`)
- `vector`   — FAISS embedding retrieval (`vector_rag`)

This app does **not** copy the retrieval code. It imports the two existing
packages and dispatches to them, so they remain the single source of truth.

## Run

From the `scaffold/` directory (so `markdown_kb` and `vector_rag` are importable):

```bash
cd scaffold
pip install -r merged/requirements.txt
# put your key in merged/.env  ->  GOOGLE_API_KEY=...
uvicorn merged.app.main:app --reload
```

Then open http://127.0.0.1:8000 for the chat UI. Use the **Markdown KB / Vector
RAG** toggle to switch modes, and **Re-index** to (re)build the index for the
selected mode.

## API

```text
GET  /health
POST /index   { "mode": "markdown" | "vector" }
POST /chat    { "query": "...", "mode": "markdown" | "vector" }
```

`mode` defaults to `markdown` if omitted. Each backend keeps its own persisted
index (`.kb/index.json` for markdown, `.kb/faiss_index/` for vector), so both can
be built and used at the same time.

Examples:

```bash
curl -X POST localhost:8000/index -H "Content-Type: application/json" -d '{"mode":"vector"}'
curl -X POST localhost:8000/chat  -H "Content-Type: application/json" \
     -d '{"query":"How long do refunds take?","mode":"markdown"}'
```
