# Knowledge Base Q&A Bot — Dual Retrieval Modes

A grounded Q&A bot over a small Markdown knowledge base, built with **FastAPI + Gemini**.
It offers **two switchable retrieval strategies**, cites every answer as `filename#heading`,
streams answers over **SSE**, and can import **PDF / Office / HTML / TXT** files into the KB.

- **Strategy A — Markdown KB** (default): `Markdown -> heading sections -> .kb/index.json -> BM25 keyword search -> Gemini`
- **Strategy B — Vector RAG**: `Markdown -> chunks -> Gemini embeddings -> FAISS (.kb/faiss_index/) -> Gemini`

If retrieval is too weak, the bot answers exactly: **"I cannot confirm from the knowledge base."**

---

## Features

- 🔀 **Dual retrieval modes**, chosen per request (`mode: "markdown_kb" | "vector_rag"`) or via the UI toggle.
- 📎 **Grounded answers with citations** (`filename#heading`) back to the source Markdown.
- 🌊 **SSE streaming** (`POST /chat/stream`): sources first, then live tokens, then a `done` event.
- 📥 **Multi-format import** (`POST /import`) via [markitdown](https://github.com/microsoft/markitdown): `raw/*.pdf|docx|pptx|xlsx|html|txt -> docs/*.md`.
- 🖥️ **Tiny HTML UI** at `/` with a mode toggle and a sources panel.
- 🐳 **Docker** packaging for one-command runs.

---

## Project layout

```
.
├── app/
│   ├── main.py             # FastAPI routes + SSE + startup index-load
│   ├── config.py           # env-driven settings
│   ├── schemas.py          # Pydantic request/response models
│   ├── markdown_utils.py   # parse .md into heading sections (+ slugify)
│   ├── llm.py              # Gemini grounding prompt + generate/stream
│   ├── importer.py         # markitdown: raw/* -> docs/*.md
│   └── retrieval/
│       ├── base.py         # Section / Hit / Retriever types
│       ├── markdown_kb.py  # Strategy A (BM25)
│       └── vector_rag.py   # Strategy B (Gemini embeddings + FAISS)
├── static/index.html       # browser UI
├── docs/                   # the Markdown knowledge base (seeded samples)
├── raw/                    # drop-zone for /import
├── .kb/                    # generated indexes (git-ignored)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Quick start (local, without Docker)

**Prerequisites:** Python 3.11+ and a free Gemini API key from
[Google AI Studio](https://aistudio.google.com/apikey).

```bash
# 1. Install dependencies (a virtual environment is recommended)
pip install -r requirements.txt

# 2. Configure your key
cp .env.example .env          # Windows PowerShell: copy .env.example .env
#   then edit .env and set GOOGLE_API_KEY=...

# 3. Run the server
uvicorn app.main:app --reload

# 4. Open the UI
#   http://localhost:8000
```

Then build the index and ask questions (see API below). The first request before indexing
will tell you the KB has not been indexed yet.

---

## API

| Method | Path           | Description                                                        |
|--------|----------------|-------------------------------------------------------------------|
| GET    | `/health`      | Liveness check → `{"status":"ok"}`                                 |
| GET    | `/`            | The HTML chat UI                                                   |
| POST   | `/index`       | Build **both** indexes from `docs/*.md`                            |
| POST   | `/chat`        | Ask a question → grounded answer + sources                         |
| POST   | `/chat/stream` | Same, streamed over SSE (sources → tokens → done)                  |
| POST   | `/import`      | Convert `raw/*` to `docs/*.md` (markitdown), then re-index         |

```bash
# Build the index
curl -X POST http://localhost:8000/index
# -> {"files_indexed":3,"sections_indexed":12,"chunks_indexed":12,"vector_index_built":true,...}

# Inspect the Markdown KB section index
cat .kb/index.json

# Ask (Markdown KB is the default mode)
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"query": "How long do refunds take?"}'
# -> answer cites refund_policy.md#refund-timeline

# Ask using Vector RAG instead
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"query": "How do I get my money back?", "mode": "vector_rag"}'

# Out-of-scope question
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"query": "Which restaurants are nearby?"}'
# -> "I cannot confirm from the knowledge base."
```

`/chat` and `/chat/stream` accept: `{"query": str, "mode"?: "markdown_kb"|"vector_rag", "top_k"?: int}`.

---

## The two retrieval modes — when to use which

| | **Markdown KB (BM25)** | **Vector RAG (FAISS)** |
|---|---|---|
| Retrieval | exact keyword match over sections | semantic similarity over chunks |
| Needs API at index time | no | yes (embeddings) |
| Best for | small KB, users use the exact terms (e.g. "refund") | larger KB, paraphrased queries (e.g. "get my money back") |
| Inspectable | yes — plain `.kb/index.json` | embeddings in `.kb/faiss_index/` |

**Default is Markdown KB** because the KB is small and inspectable. Switch to **Vector RAG**
when the KB grows or when BM25 misses synonyms. Both share the same grounding and citation rules —
only the retrieval step differs.

---

## Multi-format import (markitdown)

Drop files into `raw/` and convert them to canonical Markdown:

```bash
# put e.g. handbook.pdf, faq.docx, notes.html into raw/
curl -X POST http://localhost:8000/import
# -> converts to docs/handbook.md, docs/faq.md, docs/notes.md and rebuilds the index
```

**Why markitdown fits this project:** Markdown is the canonical knowledge format here, and
markitdown converts PDF/Word/PowerPoint/Excel/HTML straight to Markdown — so imported docs flow
through the *same* sectioning, citation, and retrieval pipeline as hand-written ones.

**PDF caveat:** citations are heading-based (`filename#heading`), but PDFs often lack clean
semantic headings, so markitdown's heading output can be uneven. For PDF-derived docs, **Vector
RAG** (chunk-based, heading-independent) is usually more reliable, and **scanned/image PDFs** need
the separate `markitdown-ocr` plugin.

---

## Tuning retrieval

Set these in `.env` (they are corpus-dependent):

- `TOP_K` — sections/chunks fed to the LLM (default 4).
- `BM25_MIN_SCORE` — minimum BM25 score to keep a section (default 1.0).
- `VECTOR_MIN_SCORE` — minimum cosine similarity to keep a chunk (default 0.45).
- `GEMINI_MODEL` — e.g. `gemini-2.0-flash` (default), `gemini-2.5-flash` (use what your key supports).

The thresholds are a first gate; the **LLM grounding prompt is the final gate** — if the retrieved
context does not answer the question, the bot still replies "I cannot confirm from the knowledge base."

---

## 🐳 Docker — what it is and why we use it here

You said you're learning Docker, so here's the short version, grounded in this project.

### The problem Docker solves
Running this app needs a specific setup: Python 3.11, FastAPI, FAISS, markitdown, etc. On a
different machine those versions may differ or be missing — the classic *"but it works on my
machine"*. Docker packages the app **together with its exact environment** so it runs the same
way everywhere.

### Two words you need: image vs container
- An **image** is a read-only *recipe/snapshot*: base OS + Python + our dependencies + our code.
  It's built from the `Dockerfile`. (Think: a class.)
- A **container** is a *running instance* of an image. (Think: an object created from that class.)
  You can start, stop, and delete containers; the image stays.

### What our `Dockerfile` does (line by line)
1. `FROM python:3.11-slim` — start from a small Linux image that already has Python 3.11.
2. `COPY requirements.txt` + `RUN pip install ...` — install deps on their own layer. Docker
   **caches** this, so editing code later doesn't re-run pip (faster rebuilds).
3. `COPY app/ static/ docs/` — copy our code and the seed knowledge base in.
4. `EXPOSE 8000` + `CMD uvicorn ...` — start the web server on port 8000 when the container runs.

### What `docker-compose.yml` does
Compose is a small config that records **how** to run the container so you don't memorize long
`docker run` flags. Ours sets three things:
- **ports** `8000:8000` — maps your `http://localhost:8000` to the container's port 8000.
- **env_file** `.env` — passes your `GOOGLE_API_KEY` into the container.
- **volumes** — the important one for persistence ↓

### Volumes = your data survives
A container's own filesystem is thrown away when you delete/rebuild it. A **volume** links a folder
on *your computer* to a folder *inside* the container. We mount:
- `./.kb` → so the generated indexes persist (no re-indexing after every rebuild),
- `./docs` → so you can edit the knowledge base on your machine,
- `./raw` → so files you drop in are visible to `POST /import`.

### Run it
```bash
# from this folder, after creating .env (copy .env.example -> .env and set your key)
docker compose up --build      # build the image and start the container
# open http://localhost:8000

docker compose logs -f         # follow the logs
docker compose down            # stop and remove the container (your .kb/ + docs/ stay, via volumes)
```

In **Docker Desktop** you'll see the built image under *Images* and the running container under
*Containers* — from there you can view logs and stop/start it with a click.

> First build downloads the base image and installs dependencies, so it takes a few minutes.
> Subsequent builds are fast thanks to layer caching.

---

## Notes & limitations (prototype)

- Generation and embeddings use **Gemini**; without `GOOGLE_API_KEY`, `/index` still builds the
  Markdown KB and BM25 search works, but Vector RAG and answer generation are unavailable.
- Retrieval thresholds are simple/static and may need tuning per corpus.
- Out of scope (documented `PROMPT.md` stretch goals): wiki index generation, answer filing,
  conversation memory, paraphrase comparison, CLI/MCP interfaces.
