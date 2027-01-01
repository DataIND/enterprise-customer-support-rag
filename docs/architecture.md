# Architecture

## Summary

The Enterprise Customer Support RAG Assistant is a multi-tenant FastAPI service. PostgreSQL with pgvector stores knowledge-base chunks. A LangChain chain embeds the question, retrieves chunks for the caller’s tenant, and asks Ollama for a grounded answer. LangSmith records each run. Ragas scores a fixed question set offline.

The LangChain retriever calls the application’s tenant-scoped SQL. The service does not use LangChain’s default PGVector tables.

## Components

| Component | Responsibility |
|---|---|
| FastAPI app | HTTP API, validation, JWT, and RBAC |
| RAG service | Calls the LangChain chain and maps the result to the API schema |
| LangChain tenant retriever | Embeds the question and calls `Retriever.search` for one `tenant_id` |
| LangChain chain | Prompt, `ChatOllama` (`qwen3:4b`, thinking off), and the abstain gate |
| Document service | Upload validation, metadata, enqueue ingestion |
| Celery worker | Docling for PDFs, token split, `OllamaEmbeddings`, persist chunks |
| PostgreSQL + pgvector | Metadata and tenant-scoped cosine search on an HNSW index |
| Redis | Celery broker and result backend |
| Ollama | Local chat (`qwen3:4b`) and embeddings (`nomic-embed-text`, 768 dimensions) |
| Ollama model pull | One-shot Compose service; pulls `LLM_MODEL` and `EMBEDDING_MODEL` from `.env` |
| LangSmith | Traces for chat and ingestion, tagged with tenant, scores, and abstain |
| Streamlit UI | Demo client: sign in as a tenant and role, ask with citations, upload and list documents. Calls the API over HTTP |
| Seed script | `scripts/seed_demo.py`: uploads `knowledge/demo/` to two demo tenants through the API and waits for ingestion |
| Open WebUI | Optional model playground (`playground` Compose profile). Talks to Ollama directly, without retrieval or tenants |
| Ragas | Offline answer scores: faithfulness, answer relevancy, context precision and context recall |

## Code layout

| Module | Contents |
|---|---|
| `app/rag/search.py` | `Retriever.search`: the tenant-scoped cosine SQL on pgvector |
| `app/rag/retriever.py` | `TenantRetriever`, a LangChain `BaseRetriever` built with one `tenant_id` |
| `app/rag/chain.py` | System prompt, abstain message, and the LCEL chain: retrieve, then abstain or generate |
| `app/rag/providers.py` | `get_chat_model()` (`ChatOllama`) and `get_embeddings()` (`OllamaEmbeddings`) |
| `app/services/rag.py` | `RAGService`: builds the retriever for the caller's tenant, runs the chain as a traced `chat` run, maps documents to API sources |
| `app/tasks/ingestion.py` | Celery task: parse, split, `embed_documents` (traced), replace chunks |
| `app/services/documents.py` | Upload validation and storage, tenant-scoped get and paged list |
| `ui/client.py` | Typed HTTP client for the API, shared by the UI and the seed script |
| `ui/streamlit_app.py` | Streamlit app: sign-in, Ask tab, Documents tab |
| `scripts/seed_demo.py` | Idempotent demo loader |
| `app/core/tracing.py` | Whether to trace, the LangSmith client, `trace_scope`, run metadata, and flushing on shutdown |

The chain takes `{"question": ...}` and returns `question`, `documents`, `answer`, and `abstained`. Each document's metadata carries `chunk_id`, `document_id`, `tenant_id`, `filename`, and `score`.

## Request paths

### Ask a question

1. The client authenticates with a JWT containing `tenant_id` and `role`.
2. `POST /api/v1/chat` accepts the question.
3. The LangChain retriever embeds the question with `nomic-embed-text` and runs the tenant-scoped cosine search.
4. Chunks below `RETRIEVAL_SIMILARITY_THRESHOLD` are dropped.
5. If no chunks remain, the chain returns the abstain message and does not call `qwen3:4b`.
6. Otherwise the chain fills the system prompt with the retrieved text and asks `qwen3:4b` for an answer. Thinking is turned off (`reasoning=False`), and any `<think>` block that still appears is removed from the answer.
7. The API returns `answer`, `abstained`, and source references (`document_id`, `chunk_id`, filename, score, excerpt).
8. When tracing is on, LangSmith stores one `chat` run with the chain's steps nested under it, tagged `answered` or `abstained`, with metadata `tenant_id`, `retrieval_scores`, `top_score`, and `abstained`.

### Document ingestion

1. An authenticated agent or admin uploads a document.
2. Metadata is stored with status `pending` and the file is written to storage. If `ingest_document.delay` fails after that commit, the document is marked `failed` and `error_message` records the enqueue error.
3. Celery task `ingest_document` parses the file (Docling for PDFs), splits the text into token windows of `CHUNK_SIZE` with `CHUNK_OVERLAP`, embeds each window with `OllamaEmbeddings`, deletes that document’s existing chunks, and inserts the new rows.
4. Status transitions: `pending` → `processing` → `ready` | `failed`. Retries leave the document `processing`. `failed` and `error_message` are written only on the last retry, or immediately when the file has no extractable text.
5. When tracing is on, the embedding step is an `embed_document_chunks` run with `document_id`, `tenant_id`, and `chunk_count`. Its inputs and outputs are counts only; document text and vectors are not sent.

### Evaluation

1. `eval/golden.json` lists questions in three categories: answerable (with a reference answer, the expected file and a verbatim quote from it), cross-tenant and off-topic. The last two should abstain.
2. Both evaluations reset a database whose name must contain `eval` and index `knowledge/demo/` with `index_document`, the function the Celery task calls.
3. `python -m eval.retrieval` runs `TenantRetriever` with the threshold off, then scores ranking (hit@1, MRR) and the answer/abstain decision at any threshold. It needs no chat model, so CI runs it against `eval/gate.json`.
4. `python -m eval.run_ragas` runs `RAGService`, as the chat endpoint does, then has an LLM judge score faithfulness, answer relevancy, context precision and context recall on answered rows. The judge reads whole chunks, not the 280-character excerpts the API returns.
5. Any retrieved or cited chunk whose `tenant_id` is not the question's tenant fails both runs.

## Tenant isolation

Every document and chunk row includes `tenant_id`. The LangChain retriever receives the tenant from the JWT and passes it into `Retriever.search`. Document reads use the same tenant. Application-level filtering is the baseline. PostgreSQL Row-Level Security remains a later hardening step.

## Design notes

- The API uses async SQLAlchemy (`AsyncSession` on psycopg 3), so database calls do not block the event loop. File writes and the Celery enqueue run in a worker thread for the same reason. The Celery worker and Alembic are synchronous and keep a sync engine on the same `DATABASE_URL`.
- Document lookups filter by `tenant_id` in SQL, so a document from another tenant is never loaded. Uploaded filenames are reduced to their base name before they are stored.
- Retrieved document text is untrusted. The system prompt tells the model to ignore instructions found inside the context.
- The JWT token route is a development reference. Production should use a managed identity provider or JWKS.
- Every search filters `document_chunks.tenant_id` and orders by cosine distance (`<=>`). A cosine HNSW index on `embedding` supports that order. On pgvector 0.8 or newer, the search enables iterative HNSW scan so the tenant filter still fills the limit.
- The embedding column is `vector(768)` for `nomic-embed-text`. If the database was created with `vector(1536)`, migration `002_embedding_hnsw` resizes the column, discards the old vectors, and marks those documents `failed`. Re-ingest them before search.
- LangSmith traces include questions and retrieved excerpts. Keep the LangSmith project private and keep `LANGSMITH_API_KEY` out of git. `app/core/tracing.py` decides whether to trace from the application's settings (`LANGSMITH_TRACING` plus a key) and passes that to LangSmith explicitly, so shell variables cannot turn it on or redirect it.
- The Streamlit UI is a client of the public API, not a second backend. It never imports `app` or touches the database, so RBAC and tenant checks apply to it like any other caller. It calls the API from the Streamlit server process, so the JWT stays out of the browser and the API needs no CORS settings.
- `GET /api/v1/documents` filters by the caller's `tenant_id` in SQL, orders by `created_at` then `id` so pages are stable, and returns the total for paging.
- `POST /api/v1/chat/token` issues a token for any tenant and role. It exists for local development and the demo, and is off when `AUTH_DEV_TOKEN_ENABLED` is false.
- Open WebUI talks to Ollama only. It does not call `POST /api/v1/chat`, and it starts only with the `playground` profile.
