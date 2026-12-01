# Enterprise Knowledge Assistant

A retrieval-augmented generation (RAG) application that answers questions from
company documents, **cites the exact source of every answer**, and **abstains**
when the documents don't contain the answer. Users can upload their own
documents, which stay private to them.

**Stack:** FastAPI · PostgreSQL · Qdrant · BGE embeddings · BM25 + cross-encoder
reranking · Groq LLM · React (Vite)

<!--
Add screenshots here once you have them, for example:
![Chat with citations](docs/screenshots/chat.png)
![My Documents page](docs/screenshots/documents.png)
-->

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Try it with a sample document](#try-it-with-a-sample-document)
- [API overview](#api-overview)
- [Design decisions](#design-decisions)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Evaluation](#evaluation)
- [Security notes](#security-notes)
- [Troubleshooting](#troubleshooting)
- [Upgrading an existing install](#upgrading-an-existing-install)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)

## Features

**Question answering**
- Answers grounded only in retrieved document text, with citations (source file
  and chunk) that are checked against what was actually retrieved
- Abstains with a fixed message instead of guessing when the documents don't
  support an answer
- Follow-up questions work: "And for contractors?" is rewritten into a
  standalone question before retrieval
- Conversation history is saved, including each answer's citations

**Documents**
- Upload PDF, DOCX or TXT files (up to 10 MB) from the browser, with
  drag-and-drop and per-file progress
- Indexing runs in the background; each document shows *Indexing…*, *Ready* or
  *Failed* (with a readable reason)
- Re-index or delete any document; deleting removes the file, its vectors and
  its record
- Uploads are private to the user who made them

**Retrieval**
- Dense (semantic) mode, or hybrid mode: dense + BM25 keyword search fused with
  Reciprocal Rank Fusion, then reranked by a cross-encoder
- Keyword indexes stay fresh: a new upload is searchable straight away, with no
  server restart

**Accounts and safety**
- JWT authentication, Argon2 password hashing
- Login throttling and timing-safe handling of unknown emails
- Per-user data isolation enforced in the vector store query itself

## How it works

**Ingestion.** The upload request returns immediately; a background job does
the slow work.

```mermaid
flowchart LR
    A["Upload<br/>PDF / DOCX / TXT"] --> B["Validate type,<br/>size and content"]
    B --> C["Respond 202 Accepted<br/>status: processing"]
    B --> D["Background job"]
    D --> E["Parse"] --> F["Chunk"] --> G["Embed with BGE"]
    G --> H[("Qdrant<br/>chunks tagged with user_id")]
    D --> I["status: indexed or failed"]
```

**Answering.**

```mermaid
flowchart TD
    Q["Question"] --> R{"Part of an existing<br/>conversation?"}
    R -- yes --> S["Rewrite as a<br/>standalone question"]
    R -- no --> T
    S --> T["Retrieve chunks this user<br/>is allowed to see"]
    T --> U["Dense search + BM25 + RRF fusion,<br/>then cross-encoder rerank"]
    U --> V{"Any relevant context?"}
    V -- no --> Z["Abstain"]
    V -- yes --> W["LLM returns JSON answer<br/>with citations"]
    W --> X{"Every citation matches<br/>the retrieved context?"}
    X -- yes --> Y["Return answer + citations"]
    X -- no --> Z
```

**Privacy model.** One Qdrant collection holds two kinds of chunk:

- *shared* chunks have no `user_id` (the company-wide corpus, visible to everyone)
- *private* chunks carry the uploader's `user_id` (visible only to them)

Every retrieval path (dense search, the BM25 index, exact-match search) goes
through `backend/app/retrieval/scope.py`. A missing user can only narrow results
to the shared corpus, never widen them.
`tests/test_retrieval_isolation.py` covers this in both dense and hybrid modes.

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic, SQLAlchemy |
| Database | PostgreSQL |
| Vector store | Qdrant |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Keyword search | BM25 (`rank-bm25`) |
| LLM | Groq (model set by `GROQ_MODEL`) |
| Auth | JWT (HS256), Argon2 via `pwdlib` |
| Frontend | React, Vite, React Router, Axios |
| Tests | pytest, in-memory Qdrant, Node's built-in test runner |

## Quick start

Requirements: Python 3.12 or newer, Node 20+, Docker.

```bash
# 1. Start PostgreSQL and Qdrant
docker compose up -d

# 2. Configure
cp .env.example .env        # then fill in JWT_SECRET_KEY, GROQ_API_KEY, GROQ_MODEL

# 3. Backend
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.ingestion.index_expanded_documents      # load the shared sample policies (once)
uvicorn app.main:app --reload

# 4. Frontend (in a second terminal)
cd frontend
npm install
npm run dev                                           # http://localhost:5173
```

Generate a JWT secret with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The first backend start downloads the embedding model (and the reranker in
hybrid mode), so it needs an internet connection and takes a few minutes.
Check `http://127.0.0.1:8000/ready` once it is running.

> **Loading the shared sample policies.** Run the indexer *before* the first
> server start, as above. The server creates an empty collection on startup,
> after which the script refuses to run unless you add `--recreate`. Be careful
> with that flag: it deletes the whole collection, **including users' private
> uploads**. They can be restored with **Re-index**, since the files are still
> on disk.

> **Port 5432 already in use?** You probably have PostgreSQL installed locally.
> Either keep using it (set `DATABASE_URL` to it and start only Qdrant with
> `docker compose up -d qdrant`), or change the port mapping in
> `docker-compose.yml` to `"5433:5432"` and use port `5433` in `DATABASE_URL`.

## Configuration

All settings are environment variables, read from `.env` in the project root.
`.env.example` has a ready-to-copy template. Retrieval and indexing settings
live in one place, `backend/app/core/settings.py`, so uploads and chat can never
point at different collections.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | none (required) | SQLAlchemy URL, e.g. `postgresql+psycopg://user:pass@localhost:5432/db` |
| `JWT_SECRET_KEY` | none (required) | Signing key for access tokens |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Token lifetime |
| `GROQ_API_KEY` | none (required) | LLM provider key |
| `GROQ_MODEL` | none (required) | LLM model name |
| `RETRIEVAL_MODE` | `dense` | `dense` or `hybrid` |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant address |
| `QDRANT_API_KEY` | none | For a secured or cloud Qdrant |
| `QDRANT_COLLECTION` | `enterprise_documents_expanded` | Collection for shared and uploaded chunks |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model |
| `EMBEDDING_DIMENSION` | `384` | Must match the model |
| `MIN_SIMILARITY` | `0.45` | Dense-mode cutoff below which the assistant abstains |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins (comma-separated) |
| `UPLOAD_DIR` | `backend/uploads` | Where uploaded files are stored |
| `HISTORY_MESSAGES` | `6` | Earlier messages used to rewrite a follow-up |
| `LOGIN_MAX_FAILURES` | `5` | Failed logins allowed per window |
| `LOGIN_WINDOW_SECONDS` | `900` | Length of that window |
| `STALE_PROCESSING_MINUTES` | `15` | After this long, a stuck *Indexing…* document can be retried or deleted |
| `KEYWORD_INDEX_CACHE_SIZE` | `64` | Per-user BM25 indexes kept in memory |
| `HOTLINE_BONUS_ENABLED` | `true` | Domain-specific ranking bonus tuned on the evaluation set (see [Evaluation](#evaluation)) |

The frontend reads one optional variable, `VITE_API_URL` (default
`http://127.0.0.1:8000`); see `frontend/.env.example`.

## Try it with a sample document

1. Register an account and log in.
2. Open **My Documents** and upload any PDF, DOCX or TXT.
3. Wait for the badge to change from *Indexing…* to *Ready*.
4. Return to the chat and ask something the document answers. The reply cites
   the file by name.
5. Ask something the document does not cover. The assistant should abstain.
6. Log in as a second user and ask the same question. They should get no answer,
   because uploads are private.

## API overview

Interactive documentation is available at `http://127.0.0.1:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/auth/register` | Create an account |
| POST | `/api/v1/auth/login` | Get an access token (throttled after repeated failures) |
| GET | `/api/v1/auth/me` | The signed-in user |
| POST | `/api/v1/documents/upload` | Upload a file; returns `202` while indexing runs |
| GET | `/api/v1/documents/` | List your documents with their status |
| GET | `/api/v1/documents/{id}` | One document |
| POST | `/api/v1/documents/{id}/reindex` | Rebuild a document's index |
| DELETE | `/api/v1/documents/{id}` | Remove file, vectors and record |
| POST | `/api/v1/chat` | Ask a question, optionally within a conversation |
| GET | `/api/v1/conversations` | List your conversations |
| GET | `/api/v1/conversations/{id}/messages` | Messages, including citations |
| DELETE | `/api/v1/conversations/{id}` | Delete a conversation |
| GET | `/health`, `/ready` | Liveness and dependency readiness |

Every document and conversation endpoint is scoped to the signed-in user.
Requesting someone else's resource returns `404`, not `403`, so its existence
is not revealed.

## Design decisions

**Background indexing.** Parsing, embedding and indexing a large PDF can take
tens of seconds. Doing that inside the upload request would freeze the server
and time out the browser, so uploads return `202` and the frontend polls the
document's status. Jobs run one at a time so a burst of uploads cannot starve
chat requests of CPU.

**Hybrid retrieval.** Dense search handles paraphrases; BM25 handles exact
terms such as names and figures. Reciprocal Rank Fusion merges the two
rankings, and a cross-encoder reranks the top candidates. The
[evaluation](#evaluation) shows what each stage buys.

**Citations are verified, not trusted.** The model must return JSON citing a
source and chunk. Each citation is checked against the chunks that were
actually retrieved, so a fabricated source can never reach the user. One bad
completion is retried once; if it is still unusable, the user gets the standard
abstention message rather than an error.

**Ownership in the query, not just the API.** Row-level checks on documents and
conversations are not enough when all chunks share one vector collection, so the
owner filter is part of every Qdrant query and every BM25 index.

**Follow-ups are rewritten before retrieval.** "What about contractors?" has
nothing to match against on its own. A short LLM call turns it into a standalone
question using the last few messages. If that call fails, the original question
is used.

**Atomic saves.** A question and its answer are stored together, after the
answer exists. A failure can never leave an unanswered question in the history.

## Project structure

```
.
├── backend/
│   ├── app/
│   │   ├── api/           # auth, documents, chat and conversation routes
│   │   ├── core/          # settings, JWT, password hashing, rate limiting, file storage
│   │   ├── database/      # SQLAlchemy models, CRUD helpers, startup migrations
│   │   ├── exceptions/    # typed errors and their HTTP handlers
│   │   ├── generation/    # prompt, citation validation, follow-up rewriting
│   │   ├── ingestion/     # parsers, chunking, embeddings, Qdrant indexer, background pipeline
│   │   ├── retrieval/     # dense, BM25, RRF fusion, reranker, per-user scope, router
│   │   ├── schemas/       # Pydantic request and response models
│   │   ├── evaluation/    # retrieval and end-to-end RAG evaluation scripts
│   │   └── main.py        # app startup and wiring
│   ├── tests/             # offline pytest suite
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/    # chat UI, upload dropzone, document list, sidebar
│       ├── context/       # auth and chat state
│       ├── hooks/         # useChat, useAuth, useDocuments (status polling)
│       ├── pages/         # Login, Register, Chat, Documents, Settings
│       ├── services/      # API client and per-feature API calls
│       └── utils/         # pure helpers, unit tested
├── data/                  # sample policies and evaluation datasets and results
├── docker-compose.yml     # PostgreSQL and Qdrant for local development
└── .env.example
```

## Tests

```bash
# Backend (100+ tests)
cd backend && pip install -r requirements-dev.txt && pytest

# Frontend
cd frontend && npm test
```

The backend suite is fully offline. It uses a temporary SQLite database, an
in-memory Qdrant, and fakes for the embedding model, reranker and LLM, so it
needs no services, no API keys and no model downloads. It always overrides
`DATABASE_URL`, so a test run can never touch your real data.

What is covered:

- **Isolation:** one user can never retrieve, read, delete or re-index another
  user's documents, in dense and hybrid modes
- **Upload flow:** accepted and rejected files, oversized files, background
  indexing, failures, cleanup of partial vectors, delete and re-index
- **Chat flow:** answers from uploads, follow-up rewriting, persisted citations,
  no orphaned messages on failure
- **Generation:** retry, safe fallback to abstention, citation validation
- **Auth:** login throttling and timing parity
- **Startup:** table creation, schema upgrade, collection setup

## Evaluation

Retrieval was evaluated on a 64-question golden set over 12 synthetic policy
documents (`data/evaluation/final/`):

| Method | Precision@1 | Recall@5 | MRR@5 |
|---|---|---|---|
| Dense | 79.7% | 96.9% | 0.872 |
| BM25 | 85.9% | 96.9% | 0.911 |
| Hybrid (RRF) | 82.8% | 98.4% | 0.900 |
| Hybrid + cross-encoder | **89.1%** | **100%** | **0.943** |

Reading the results: on this corpus BM25 alone beats plain fusion at rank 1,
and the cross-encoder is what lifts hybrid retrieval to the top. Re-run the
scripts in `backend/app/evaluation/` after changing chunking, models or the
fusion step.

Caveats: the corpus is small and synthetic, and the hotline-wording bonus in the
fusion step was tuned on this same set (`HOTLINE_BONUS_ENABLED=false` disables
it). Treat these numbers as a controlled comparison between methods, not a
prediction for arbitrary documents.

## Security notes

Implemented:

- Passwords hashed with Argon2; JWT access tokens with expiry
- Failed logins throttled per client and email; unknown emails take the same
  time as wrong passwords
- Uploads: extension allow-list, file-signature check, size limit enforced while
  streaming, stored under a random name (the original name is never used as a
  path)
- Internal error details are logged, never returned to the client
- Document text is treated as untrusted data in the prompt
- Per-user isolation in the vector store, with tests

Worth knowing:

- Access tokens are stored in `localStorage`, so an XSS bug would expose them
- Registering an existing email returns a distinct error, which reveals that the
  address has an account
- Behind a reverse proxy, make sure the real client IP reaches the app (for
  example `uvicorn --proxy-headers`); otherwise all users share one login
  throttle bucket

## Troubleshooting

| Problem | Fix |
|---|---|
| `JWT_SECRET_KEY` or `DATABASE_URL` error on start | `.env` must be in the project root, next to `backend/` and `frontend/` |
| `docker compose up` fails with "address already in use" on 5432 | See the port note under [Quick start](#quick-start) |
| Cannot connect to PostgreSQL or Qdrant | Run `docker compose ps` and check both are up |
| Chat says it could not generate a response | Check `GROQ_API_KEY` and `GROQ_MODEL` |
| Browser shows a CORS error | Run the frontend on port 5173, or add its origin to `CORS_ORIGINS` |
| A document is stuck on *Indexing…* | Check the backend terminal for errors. After 15 minutes it can be re-indexed or deleted |
| A document shows *Failed* | Read the reason shown under it. Scanned PDFs have no extractable text and are not supported |
| Older documents never answer questions | Click **Re-index** on them (see below) |
| Indexer says the collection already exists | Expected after the server has started once. Only add `--recreate` if you accept deleting every uploaded document's vectors |

## Upgrading an existing install

- **Database:** the `messages.citations`, `messages.is_answerable` and
  `documents.error_message` columns are added automatically on startup.
- **Documents uploaded before this version** were indexed into a collection
  that chat never searched. Open **My Documents** and click **Re-index** to move
  them into the searchable collection. The old `enterprise_documents` collection
  can then be deleted.

## Known limitations

- Scanned or image-only PDFs have no extractable text and are rejected (no OCR)
- The login throttle and the keyword-index cache live in process memory, which
  is fine for one server process; use Redis if you run several workers
- Access tokens expire after 30 minutes with no refresh flow; an expired session
  redirects to the login page
- Schema upgrades use a small startup helper (`app/database/migrations.py`);
  adopt Alembic if the schema keeps growing
- Documents are stored on local disk, so a multi-server deployment needs shared
  storage such as S3
- The evaluation corpus is small and synthetic

## Roadmap

- Streaming answers to the chat UI
- OCR for scanned PDFs
- CI that runs the test suites on every push
- Evaluation on a larger, real-world corpus, with a regression check in CI
- Refresh tokens and httpOnly cookies
- Hosted demo deployment
