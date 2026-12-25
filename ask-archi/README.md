# Ask Archi AI — Backend & Embedded Portfolio Widget

**Ask Archi AI** is a compact floating AI assistant embedded directly inside your existing portfolio HTML (`Archi Sharma _ AI and ML portfolio.html`), powered by an isolated **FastAPI + RAG + Gemini API** backend inside `ask-archi/`.

There is **no separate React/Vite app** — your existing portfolio website is the only user-facing site.

---

## Architecture

- **Frontend (embedded in existing portfolio):**
  - Small floating button in the bottom-right corner (`#aa-root`).
  - Compact glassmorphic chat window (`Ask Archi AI`) matching the portfolio's dark navy (`#090824`), cyan (`#38eaff`), pink (`#ff3fae`), `Chakra Petch`, and `Orbitron` styling.
  - All CSS and JavaScript are strictly scoped under `#aa-root` / `.aa-*` and an IIFE so nothing interferes with existing portfolio sections, animations, navigation, or styles.
  - Communicates over SSE streaming with `POST /api/chat` (zero API keys in frontend HTML/JS).
- **Backend (`ask-archi/backend/`):**
  - FastAPI + SQLAlchemy (SQLite local default, PostgreSQL-ready via `DATABASE_URL`).
  - Provider-independent LLM adapter defaulting to **Gemini (`gemini-3.5-flash-lite`)**; also supports OpenAI, OpenRouter, and local Ollama via `.env`.
  - Hybrid RAG pipeline (`gemini-embedding-001` neural embeddings when `GEMINI_API_KEY` is set + coverage-weighted BM25 + confidence scoring + local hashed fallback).
  - Prompt-injection defenses, `<trusted_knowledge>` isolation, rate limiting (`slowapi`), and admin-protected `POST /api/knowledge/ingest`.
- **Knowledge Base (`ask-archi/data/`):**
  - Verified profile, education, skills, goals, achievements, structured projects (`projects.json`), individual vs. team attribution notes, and research write-ups.

---

## Folder Structure

```text
poertfolio/
├── Archi Sharma _ AI and ML portfolio.html   # Existing portfolio + isolated floating Ask Archi AI widget
└── ask-archi/
    ├── backend/
    │   ├── api/                  # FastAPI routes (chat, knowledge, projects, voice, health)
    │   ├── ai/                   # LLM adapters, mode prompts, prompt-injection guardrails
    │   ├── rag/                  # Chunker, embeddings, SQL vector store, hybrid retriever, indexer
    │   ├── knowledge/            # SQLAlchemy DB & safe file loaders
    │   ├── config/               # Pydantic settings from .env
    │   ├── Dockerfile            # Production container for Render / Railway / Fly.io
    │   ├── requirements.txt
    │   └── start.ps1
    ├── data/
    │   ├── profile/              # Verified bio, education, skills, goals, achievements
    │   ├── projects/             # projects.json + individual vs. team notes
    │   ├── research/             # Research write-ups
    │   └── documents/            # Drop-in PDF / MD / TXT / JSON documents
    ├── tests/                    # Automated pytest suite
    ├── .env.example
    ├── .gitignore
    ├── docker-compose.yml
    └── README.md
```

---

## Running Locally (Windows PowerShell)

### 1. Environment Variables
If you haven't created `ask-archi/.env` yet:

```powershell
cd C:\Users\archi\OneDrive\Desktop\poertfolio\ask-archi
Copy-Item .env.example .env
notepad .env
```

Set:
- `GEMINI_API_KEY` (from [Google AI Studio](https://aistudio.google.com/apikey))
- `GEMINI_MODEL=gemini-3.5-flash-lite`
- `ADMIN_API_KEY` (optional random secret to enable `POST /api/knowledge/ingest`)

### 2. Start the Backend

```powershell
cd C:\Users\archi\OneDrive\Desktop\poertfolio\ask-archi
.\backend\start.ps1
```

Or run manually from `ask-archi\` (note `backend.main:app`, **not** `main:app` from inside `backend\`):

```powershell
cd C:\Users\archi\OneDrive\Desktop\poertfolio\ask-archi
.\backend\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify health at `http://127.0.0.1:8000/api/health`.

### 3. Open Your Portfolio
Open `Archi Sharma _ AI and ML portfolio.html` directly or serve it locally:

```powershell
cd C:\Users\archi\OneDrive\Desktop\poertfolio
python -m http.server 3000 --bind 127.0.0.1
```

Visit `http://127.0.0.1:3000/Archi%20Sharma%20_%20AI%20and%20ML%20portfolio.html` and click the floating Ask Archi AI button in the bottom-right corner.

---

## Connecting After Deployment (Public 24/7 Hosting)

1. **Deploy the backend** (e.g., Render, Railway, or Fly.io) using root directory **`ask-archi`** and Dockerfile **`backend/Dockerfile`**:
   - Set environment variables: `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash-lite`, `EMBEDDING_PROVIDER=auto`, `ADMIN_API_KEY`, and `ALLOWED_ORIGINS=https://archisharma158-cmd.github.io` (replace with your exact live portfolio URL).
   - Optional persistent DB: set `DATABASE_URL=postgresql+psycopg://...`.
   - Health check path: `/api/health`.
2. **Point the floating widget to your live backend URL:**
   - In `Archi Sharma _ AI and ML portfolio.html`, change **one attribute** on `#aa-root`:
     ```html
     <div id="aa-root" data-api-base="https://YOUR-BACKEND-URL.onrender.com">
     ```
   - Never put `GEMINI_API_KEY` or any secret in the HTML or JavaScript.

---

## Running Tests

```powershell
cd C:\Users\archi\OneDrive\Desktop\poertfolio\ask-archi
.\backend\.venv\Scripts\pytest.exe -v tests
```

## Updating Knowledge Base

Drop verified `.md`, `.txt`, `.json`, or `.pdf` files into `ask-archi/data/documents/` (or edit files in `data/profile/`, `data/projects/`, `data/research/`) and restart the backend — changed files re-index automatically.
