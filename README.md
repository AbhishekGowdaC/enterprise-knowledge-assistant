# Enterprise Knowledge Assistant

A retrieval-augmented generation (RAG) app that answers questions from company
documents, **cites its sources**, and **abstains** when the documents don't
contain the answer. Users can upload their own documents, which stay private to
them.

**Stack:** FastAPI · PostgreSQL · Qdrant · BGE embeddings · BM25 + cross-encoder
reranking · Groq LLM · React (Vite)

## How it works

```
Upload ─► save file ─► 202 Accepted ─► background job:
                                       parse ─► chunk ─► embed ─► index in Qdrant
                                       (status: processing → indexed / failed)

Question ─► rewrite follow-up as standalone question (if in a conversation)
         ─► retrieve (dense, or dense + BM25 + RRF + cross-encoder rerank)
         ─► generate JSON answer ─► validate every citation against the
            retrieved context ─► answer, or abstain
```

**Privacy model.** One Qdrant collection holds two kinds of chunk:

- *shared* chunks have no `user_id` (the company-wide corpus, visible to everyone)
- *private* chunks carry the uploader's `user_id` (visible only to them)

Every retrieval path (dense search, BM25 index, exact-match search) goes through
`app/retrieval/scope.py`. Omitting a user can only ever narrow results to the
shared corpus, never widen them. `tests/test_retrieval_isolation.py` covers this.

## Quick start

Requirements: Python 3.12, Node 20+, Docker.

```bash
# 1. Services
docker compose up -d

# 2. Config
cp .env.example .env        # then fill in JWT_SECRET_KEY, GROQ_API_KEY, GROQ_MODEL

# 3. Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.ingestion.index_expanded_documents   # load the shared sample policies (once)
uvicorn app.main:app --reload

# 4. Frontend (new terminal)
cd frontend
npm install
npm run dev                  # http://localhost:5173
```

> **Loading the shared sample policies:** run the indexer *before* the first server
> start, as above. The server creates an empty collection on startup, after which
> the script refuses to run unless you add `--recreate`. Be careful with that flag:
> it deletes the whole collection, **including users' private uploads** (they can
> be restored with **Re-index**, since the files are still on disk).

Then register, open **My Documents**, upload a PDF, DOCX or TXT (up to 10 MB),
wait for the *Ready* badge, and ask a question in the chat.

## Configuration

All settings are environment variables; see `.env.example` for the full list.
Retrieval and indexing settings live in one place, `backend/app/core/settings.py`,
so uploads and chat can't point at different collections.

## API overview

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/auth/register`, `/login` | Create account, get a JWT |
| POST | `/api/v1/documents/upload` | Upload; returns `202` while indexing runs |
| GET | `/api/v1/documents/` | List your documents with status |
| POST | `/api/v1/documents/{id}/reindex` | Rebuild a document's index |
| DELETE | `/api/v1/documents/{id}` | Remove file, vectors and record |
| POST | `/api/v1/chat` | Ask a question (optionally in a conversation) |
| GET | `/api/v1/conversations[/{id}/messages]` | History, including citations |
| GET | `/health`, `/ready` | Liveness / dependency readiness |

Interactive docs at `http://127.0.0.1:8000/docs`.

## Tests

```bash
cd backend && pip install -r requirements-dev.txt && pytest
cd frontend && npm test
```

The backend suite is fully offline: it uses a temporary SQLite database, an
in-memory Qdrant, and fakes for the embedding model, reranker and LLM. It never
reads your real `DATABASE_URL`.

## Evaluation

Retrieval was evaluated on a 64-question golden set over 12 synthetic policy
documents (`data/evaluation/final/`):

| Method | Precision@1 | Recall@5 | MRR@5 |
|---|---|---|---|
| Dense | 79.7% | 96.9% | 0.872 |
| BM25 | 85.9% | 96.9% | 0.911 |
| Hybrid (RRF) | 82.8% | 98.4% | 0.900 |
| Hybrid + cross-encoder | **89.1%** | **100%** | **0.943** |

Caveats: the corpus is small and synthetic, and the hotline-wording bonus in
the fusion step was tuned on this same set (`HOTLINE_BONUS_ENABLED=false`
disables it). Treat these numbers as a controlled comparison between methods,
not a prediction for arbitrary documents.

## Upgrading an existing install

- **Database:** the new `messages.citations`, `messages.is_answerable` and
  `documents.error_message` columns are added automatically on startup.
- **Documents uploaded before this version** were indexed into a collection
  that chat never searched. Open **My Documents** and click **Re-index** to move
  them into the searchable collection. The old `enterprise_documents` collection
  can then be deleted.

## Known limitations

- Scanned / image-only PDFs have no extractable text and are rejected (no OCR).
- The login throttle and keyword-index cache live in process memory, which is
  fine for one server process; use Redis if you run several workers.
- Access tokens are kept in `localStorage` and expire after 30 minutes with no
  refresh flow; an expired session redirects to the login page.
- Schema upgrades use a small startup helper (`app/database/migrations.py`);
  adopt Alembic if the schema keeps growing.
