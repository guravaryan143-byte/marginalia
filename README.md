# Marginalia — secure document Q&A

Upload PDF, text or Markdown files, then ask questions in plain language. Answers are generated **only from your documents**, stream in token by token, and cite the exact passages (file, page, excerpt) they came from.

Marginalia is a **Streamlit** interface in front of a **FastAPI** backend (`/api/v1`), with **SQLAlchemy + Alembic**, **PostgreSQL + pgvector** (SQLite for zero-setup development) and a pluggable LLM / embedding layer (Claude, OpenAI, or any OpenAI-compatible server).

| Chat with cited sources | Mobile |
|---|---|
| ![Chat](docs/screenshots/chat-desktop.png) | ![Mobile](docs/screenshots/chat-mobile.png) |

## Contents

1. [Features](#1-features) · 2. [Architecture](#2-architecture) · 3. [Technology stack](#3-technology-stack) · 4. [Prerequisites](#4-prerequisites) · 5. [Install (Windows PowerShell)](#5-install-windows-powershell) · 6. [Environment variables](#6-environment-variables) · 7. [Database](#7-database-and-vector-database) · 8. [Migrations](#8-migrations) · 9. [Run](#9-run) · 10. [API reference](#10-api-reference) · 11. [How a question is answered](#11-how-a-question-is-answered) · 12. [Security](#12-security) · 13. [Tests](#13-tests) · 14. [Deployment](#14-deployment) · 15. [Layout](#15-layout) · 16. [Troubleshooting](#16-troubleshooting) · 17. [Known limitations](#17-known-limitations) · 18. [License](#18-license)

## 1. Features

- Upload PDF, TXT and Markdown; duplicates are detected by content hash.
- Grounded answers with numbered citations that are validated against the passages actually retrieved.
- True token streaming from the model to the browser (Server-Sent Events between the API and the UI).
- Conversation history, per-document search scope, and a Knowledge page that searches passages without calling the model.
- HTTP API with OpenAPI docs, readiness and liveness probes, request ids, structured JSON logs.
- Optional shared-password protection with short-lived signed tokens, rate limiting, strict CORS and upload validation.

## 2. Architecture

```
Browser ──► Streamlit UI (app/main.py, app/ui)                       holds no API keys, no DB access
                │  app/ui/api_client.py  (HTTP, timeouts, error mapping, SSE parsing)
                ▼
            FastAPI backend (backend/)   /api/v1/...                 auth · rate limits · validation · errors
                │  reuses the existing services; no logic is duplicated
                ▼
            Services      DocumentService · ConversationService · Container     (app/services)
                │
                ▼
            RAG pipeline  retrieve → prompt → stream → sanitise → validate citations     (app/rag)
                │
                ├── Retriever → VectorStore (pgvector | numpy)       (app/retrieval)
                ├── Embedder  (OpenAI-compatible | fastembed)        (app/embeddings)
                └── LLMService (Anthropic | OpenAI-compatible)       (app/llm)
                │
                ▼
            SQLAlchemy models + Alembic migrations                   (app/models, app/database, migrations)
```

Key decisions:

- **The UI is a client of the API.** The Streamlit process never opens the database and never calls an AI provider, so it does not load their credentials (`app/config/frontend.py` reads only the few variables the UI needs).
- **One service layer.** Routers in `backend/routers` translate HTTP to calls on the same `Container` the app always used.
- **Database sessions** are opened per service call by `session_scope` (commit on success, rollback on any error, always closed). The API does not keep a session open across a request.
- **Uploads are indexed before the API replies** (`POST /documents` returns the final status, `failed` included). Very large files therefore take a while; the UI allows `API_UPLOAD_TIMEOUT_SECONDS` (300 s).

## 3. Technology stack

Python 3.11+ · Streamlit · FastAPI + Uvicorn · Pydantic v2 · SQLAlchemy 2.x · Alembic · PostgreSQL + pgvector (SQLite for development) · PyJWT · httpx · pypdf · NumPy · Anthropic and OpenAI SDKs · FastEmbed (optional) · Pytest.

## 4. Prerequisites

- Python 3.11 or newer (developed and tested on 3.12)
- An API key for the language model, and one for embeddings (or use local `fastembed` embeddings, which need no key)
- Optional, for production: PostgreSQL 15+ with the [pgvector](https://github.com/pgvector/pgvector) extension

## 5. Install (Windows PowerShell)

```powershell
cd marginalia
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt      # only needed to run the tests
```

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`.

## 6. Environment variables

For configuration, provider credentials, and production settings, use the guidance in this section and the example values in `.env.example`.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

`.env` is ignored by Git. Every backend variable is read in one place, `app/config/settings.py`, and validated at start-up. The shipped placeholder values (`replace-with-your-key`) count as **not set**.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` (`openai` also covers any OpenAI-compatible server) |
| `LLM_MODEL` | `claude-sonnet-5-5` | Model name for the provider |
| `LLM_API_KEY` | — | Server-side only; never sent to the browser or the Streamlit process |
| `LLM_BASE_URL` | — | Custom endpoint, e.g. `http://localhost:11434/v1` for Ollama |
| `LLM_TEMPERATURE` | `0.2` | OpenAI-compatible providers only |
| `LLM_MAX_TOKENS` | `1024` | Maximum answer length |
| `LLM_STREAMING` | `true` | `false` falls back to one block per answer |
| `EMBEDDING_PROVIDER` | `openai` | `openai` or `fastembed` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_API_KEY` | — | Falls back to `LLM_API_KEY` when `LLM_PROVIDER=openai` |
| `EMBEDDING_DIM` | `1536` | Must match the model; fixed when the schema is created |
| `DATABASE_URL` | `sqlite:///./data/app.db` | SQLite or `postgresql://user:pass@host:5432/db` |
| `AUTO_MIGRATE` | `true` | Apply migrations on start-up. **Set `false` for PostgreSQL in production** and migrate as a deploy step |
| `UPLOAD_DIR` | `./data/uploads` | Where uploaded files are stored |
| `MAX_UPLOAD_SIZE_MB` | `25` | Also set `maxUploadSize` in `.streamlit/config.toml` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters per passage and overlap |
| `TOP_K` / `SIMILARITY_THRESHOLD` / `RERANK` | `5` / `0.25` / `mmr` | Retrieval tuning |
| `APP_PASSWORD` | — | Optional shared password. **When set, `JWT_SECRET_KEY` is required** |
| `JWT_SECRET_KEY` | — | Token signing key. At least 32 / 48 / 64 characters for HS256 / HS384 / HS512. Generate: `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `JWT_ALGORITHM` | `HS256` | `HS256`, `HS384` or `HS512` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Token lifetime (1 to 1440) |
| `API_BASE_URL` | `http://127.0.0.1:8100` | Where the Streamlit app finds Marginalia's API |
| `CORS_ORIGINS` | `http://localhost:8501` | Comma-separated allowlist of browser origins. `*` is rejected at start-up |
| `API_DOCS_ENABLED` | `true` | Serve `/docs`, `/redoc`, `/openapi.json` |
| `API_TIMEOUT_SECONDS` / `API_STREAM_TIMEOUT_SECONDS` / `API_UPLOAD_TIMEOUT_SECONDS` | `30` / `120` / `300` | UI-to-API timeouts (stream: longest silence between events) |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per client IP, all `/api/` routes (`0` disables) |
| `LOGIN_RATE_LIMIT_PER_MINUTE` / `CHAT_RATE_LIMIT_PER_MINUTE` / `UPLOAD_RATE_LIMIT_PER_MINUTE` | `10` / `30` / `20` | Per client IP |
| `LOG_LEVEL` | `INFO` | Log verbosity |

Missing keys never crash the app: it starts, shows "Setup needed", and API calls that need them return `503` naming the variable to set. Start-up **does** fail fast (with the fix in the message) when `APP_PASSWORD` is set without a strong `JWT_SECRET_KEY`.

## 7. Database and vector database

**Development (default):** nothing to do. SQLite stores everything, including embeddings; similarity is computed exactly in memory. The `data/` folder is created automatically.

**Production: PostgreSQL + pgvector.** Vector search runs inside the database using an HNSW index.

```powershell
docker run -d --name marginalia-db -p 5432:5432 `
  -e POSTGRES_USER=rag_user -e POSTGRES_PASSWORD=change-me -e POSTGRES_DB=rag `
  pgvector/pgvector:pg16
```

Then set `DATABASE_URL=postgresql://rag_user:change-me@localhost:5432/rag`. The first migration runs `CREATE EXTENSION vector`, which needs a role allowed to do so. If the application role is not, an administrator runs `CREATE EXTENSION vector;` once in that database (the API then starts normally; without it, start-up stops with exactly that instruction).

`EMBEDDING_DIM` becomes the width of the `vector` column. To switch to a model with a different size, use a new database, update `EMBEDDING_DIM`, and re-upload your documents.

## 8. Migrations

Schema changes are Alembic migrations in `migrations/versions/` (currently one revision, `0001`).

```powershell
python -m app.database.migrate            # upgrade to the latest schema (creates data/ for SQLite if needed)
python -m app.database.migrate current    # show the applied revision
python -m app.database.migrate history
alembic upgrade head                      # equivalent to the first command
alembic check                             # fails if the models and the migrations disagree
alembic downgrade base                    # roll everything back (disposable databases only!)
```

The HNSW index is created by hand-written SQL in `0001`; `migrations/env.py` tells autogenerate to leave it alone, so `alembic revision --autogenerate` will not propose dropping it.

With `AUTO_MIGRATE=true` the API upgrades the schema when it starts. For PostgreSQL in production set it to `false` and run `python -m app.database.migrate` as a deliberate deploy step; the API then refuses to start on an outdated schema and says so. `GET /ready` reports `schema: fail` in that state.

## 9. Run

Two processes, two terminals.

**Terminal 1 — the API:**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:create_app --factory --host 127.0.0.1 --port 8100
```

Check it: <http://127.0.0.1:8100/health>, <http://127.0.0.1:8100/ready>, and the interactive docs at <http://127.0.0.1:8100/docs>.

**Terminal 2 — the Streamlit UI:**

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app/main.py
```

Open <http://localhost:8501>. The API listens at <http://127.0.0.1:8100> to avoid conflicts with other local services. If it is not running, the page says so and shows the command to start it.

## 10. API reference

All routes are under `/api/v1` (interactive documentation: `/docs`). When `APP_PASSWORD` is set, everything except the rows marked *public* needs `Authorization: Bearer <token>`. Every error has the same shape: `{"error": {"code", "message", "request_id"}}`.

| Method and path | Purpose | Notes |
|---|---|---|
| `GET /health` (also `/api/v1/health`) | Liveness | *public*, not rate limited at the root |
| `GET /ready` (also `/api/v1/ready`) | Readiness: database reachable and schema at head | *public*, `503` when not ready |
| `GET /api/v1/auth/status` | Is a password required? | *public* |
| `POST /api/v1/auth/login` | `{"password"}` → `{"access_token", "token_type", "expires_in"}` | *public*, `401` wrong password, strictly rate limited |
| `POST /api/v1/documents` | Multipart upload (`file`) | `201` new, `200` duplicate, `413`/`415`/`400`/`422` per problem; returns final `status` |
| `GET /api/v1/documents` | List, newest first | |
| `GET /api/v1/documents/{id}` | One document with processing status | `404` unknown |
| `DELETE /api/v1/documents/{id}` | Delete document, passages and stored file | `204` |
| `POST /api/v1/conversations` · `GET /api/v1/conversations` | Create · list | |
| `GET /api/v1/conversations/{id}` · `DELETE …` | Messages with sources · delete | |
| `POST /api/v1/chat` | `{"message", "conversation_id"?, "document_ids"?, "top_k"?, "threshold"?}` → answer, sources, `invalid_citations` | |
| `POST /api/v1/chat/stream` | Same request, answer as Server-Sent Events | events `meta`, `token`, `done`, `error` |
| `GET /api/v1/knowledge/stats` | Document and passage counts | |
| `POST /api/v1/knowledge/search` | Passage search without the model | |
| `GET /api/v1/system/info` | Non-secret runtime configuration and setup problems | never contains key values |

Example with a password-protected workspace (PowerShell):

```powershell
$token = (Invoke-RestMethod -Method Post http://127.0.0.1:8100/api/v1/auth/login -ContentType application/json `
          -Body '{"password":"your-password"}').access_token
Invoke-RestMethod http://127.0.0.1:8100/api/v1/knowledge/stats -Headers @{ Authorization = "Bearer $token" }
```

**Streaming protocol.** Failures that can be reported with an HTTP status (unknown conversation, missing configuration, rate limit) are returned before the stream starts. After that, a failure arrives as an `error` event. `done.message.content` is the authoritative final text. If the client disconnects mid-answer, the answer is not stored.

## 11. How a question is answered

1. **Query processing.** For follow-ups the question is rewritten into a standalone search query using recent history; if that call fails, the original question is used.
2. **Retrieval.** The query is embedded and the vector store returns the most similar passages (cosine similarity), filtered by the threshold and optional document selection, then reranked with MMR.
3. **Context.** Passages are numbered `[1]…[n]` within a character budget. Document text is escaped so it cannot close the `<source>` tags.
4. **Generation.** The prompt tells the model to answer only from the numbered excerpts, cite with `[n]`, say when the documents do not contain the answer, and treat excerpt text as data, not instructions. Tokens stream to the client as they arrive.
5. **Output hardening.** Streamed text passes through a sanitiser (see Security).
6. **Citations.** Every `[n]` is checked against the passages actually retrieved; invented markers are removed and reported in `invalid_citations`.
7. **No evidence, no model call.** If nothing clears the threshold the app says so directly and never asks the model to guess.

## 12. Security

**Authentication.** Set `APP_PASSWORD` (and `JWT_SECRET_KEY`) to protect the workspace. `POST /auth/login` compares the password in constant time against the deployment secret and issues an HS256/384/512 JWT (`iss`, `aud`, `sub`, `iat`, `nbf`, `exp`, `jti`); verification fixes the algorithm, requires every claim, and rejects expired, forged, unsigned (`alg: none`) and wrong-audience tokens. The password lives only in the environment: there is no password table, so there is nothing to hash. The Streamlit app keeps the token in the server-side session, not in the browser. Tokens are stateless: **signing out clears the session but does not revoke a token before it expires** (default 30 minutes).

**Authorization.** This is a **single shared workspace**. Anyone with the password sees every document and conversation; there are no per-user accounts and no per-user isolation. For anything beyond a trusted group, put it behind your identity provider.

**API protection.**
- CORS: explicit origin allowlist (`CORS_ORIGINS`), no wildcard, no credentials. Streamlit calls the API from its server process, so CORS matters only for other browser clients.
- Request limits: 256 KiB for JSON bodies, `MAX_UPLOAD_SIZE_MB` (+1 MiB multipart overhead) for uploads, enforced on `Content-Length` and while streaming.
- Rate limits per client IP: global, login, chat and upload. They are **in memory per API process** (several workers count separately) and key on the connecting address, so behind a reverse proxy configure the proxy headers deliberately (not tested here).
- Security headers on every response (`nosniff`, `X-Frame-Options: DENY`, `no-referrer`, `Cache-Control: no-store`, a `default-src 'none'` CSP, HSTS over HTTPS); `/docs` gets a CSP that allows its CDN assets.
- Errors never echo user input or internal detail; unexpected errors return a generic `500` with a request id, and the detail goes to the server log.
- Secrets are redacted from every log line and traceback (including secrets with quotes or backslashes); the access log records method, path and status, not query strings or bodies.

**Uploads.** Extension allow-list (`.pdf`, `.txt`, `.md`), declared content-type allow-list, size cap, content sniffing (a `.pdf` must be a PDF, text must be UTF-8 without NUL bytes), page cap, sanitised display names. Files are stored under random server-chosen names inside `UPLOAD_DIR`, so a user-supplied name never becomes a path.

**RAG.** Document text is untrusted: escaped inside the prompt, labelled as data, and the model is told to ignore instructions found in it. Model output is sanitised, **also while streaming and whatever the token boundaries**: Markdown images and `<img>` removed, active HTML elements (`script`, `iframe`, `form`, `svg`, …) neutralised, `javascript:`/`vbscript:`/`data:`/`file:` link targets dropped. Citations are validated against retrieved passages. This is defence in depth for Markdown renderers, not a full HTML sanitiser: a client that renders model output as raw HTML must still sanitise it.

**Database.** SQLAlchemy ORM and bound parameters only (including the pgvector query).

## 13. Tests

```powershell
python -m pytest -q                               # 340 tests, no paid APIs, no network (the 14 PostgreSQL tests are skipped without a server)
python -m pytest --cov=app --cov=backend          # with coverage
$env:TEST_DATABASE_URL="postgresql://rag_user:change-me@localhost:5432/rag_test"
python -m pytest -m postgres                      # the 14 PostgreSQL + pgvector tests (WIPES that database!)
```

Latest verified local run: **340 passed, 14 skipped**. The skipped tests require a disposable PostgreSQL + pgvector test database.

Only the two external services (embedding API, LLM API) are replaced by fakes. Everything else is real: SQLite or PostgreSQL, migrations, PDF parsing, chunking, vector search, the RAG pipeline, the FastAPI app, and the Streamlit script itself (driven through Streamlit's `AppTest`, calling the in-process API).

## 14. Deployment

- Run the API with a process manager behind a TLS-terminating reverse proxy: `python -m uvicorn backend.main:create_app --factory --host 127.0.0.1 --port 8100`. Run Streamlit separately with `API_BASE_URL` pointing at the API.
- Set `APP_PASSWORD` and a strong `JWT_SECRET_KEY`; set `CORS_ORIGINS` to your real origin(s); consider `API_DOCS_ENABLED=false`.
- Use PostgreSQL with `AUTO_MIGRATE=false` and run `python -m app.database.migrate` as part of each deploy. Use `/health` for liveness and `/ready` for readiness probes.
- Rate limits and message numbering are coordinated **per process**. Prefer a single API worker (the work is I/O bound), or enforce limits at the proxy if you scale out.
- Shutdown is graceful: on SIGTERM the server finishes in-flight requests and disposes the database engine.
- Back up the database and `UPLOAD_DIR` together.

## 15. Layout

```
backend/
  main.py            app factory, lifespan, middleware wiring
  dependencies.py    container, auth, per-route rate limits
  middleware.py      request id + headers + access log, body size limit, rate limit
  errors.py          one error envelope
  routers/           health, auth, documents, conversations, chat, knowledge, system
  schemas/           Pydantic request/response models
  core/              start-up validation, JWT and rate limiter
app/
  main.py            Streamlit entry point
  config/            backend settings and the small frontend settings
  core/              errors, upload security, log redaction, output sanitising
  database/          engine, session scope, portable vector column, migration helpers
  models/            ORM tables and plain data objects
  ingestion/ embeddings/ retrieval/ llm/ rag/ services/
  ui/                api_client, theme, effects, components, pages
migrations/          Alembic
tests/
```

## 16. Troubleshooting

| Symptom | Fix |
|---|---|
| UI says "Cannot reach the Marginalia API" | Start the API (section 9) and check `API_BASE_URL` |
| API refuses to start: "JWT_SECRET_KEY is required" | `APP_PASSWORD` is set; add a strong `JWT_SECRET_KEY` |
| Sent back to the sign-in form after a while | The token expired (`ACCESS_TOKEN_EXPIRE_MINUTES`); sign in again |
| `429 Too many requests` | A rate limit was hit; wait for `Retry-After` seconds or raise the limit |
| "Setup needed" / `503 … LLM_API_KEY` or `EMBEDDING_API_KEY` | Set the key in `.env` (placeholders count as unset) and restart the API |
| `Invalid configuration — …` | A value in `.env` is out of range; the message names it |
| "different vector size than EMBEDDING_DIM" | Set `EMBEDDING_DIM` to the model's size, use a fresh database, re-upload |
| "No readable text was found. Scanned PDFs need OCR" | Run OCR first (e.g. `ocrmypdf`) |
| "The database schema is out of date" | `python -m app.database.migrate` |
| "may not create the pgvector extension" | An administrator runs `CREATE EXTENSION vector;` once in that database |
| Upload rejected as too large | Raise `MAX_UPLOAD_SIZE_MB` and `maxUploadSize` in `.streamlit/config.toml` |
| `ModuleNotFoundError: app` or `backend` | Run commands from the project root |

## 17. Known limitations

- Shared workspace only: no user accounts or per-user data isolation; tokens cannot be revoked before they expire.
- Rate limiting and message numbering are per process (see Deployment). `messages.seq` has no database-level uniqueness constraint; adding one is a future migration.
- Uploads are processed inside the request, so very large files make the caller wait; there is no background job queue or live progress.
- Scanned PDFs are not OCR'd; chunks never cross page boundaries.
- With SQLite, search compares against every stored passage in memory; use PostgreSQL + pgvector for large libraries.
- Output sanitising targets Markdown renderers (see Security).

## 18. License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Aryan Gurav. Third-party packages keep their own licenses.
