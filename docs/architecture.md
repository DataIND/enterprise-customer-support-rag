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
| LangChain chain | Prompt, `ChatOllama` (`qwen3:4b`), and the abstain gate |
| Document service | Upload validation, metadata, enqueue ingestion |
| Celery worker | Docling for PDFs, token split, `OllamaEmbeddings`, persist chunks |
| PostgreSQL + pgvector | Metadata and tenant-scoped cosine search on an HNSW index |
| Redis | Celery broker and result backend |
| Ollama | Local chat (`qwen3:4b`) and embeddings (`nomic-embed-text`, 768 dimensions) |
| Ollama model pull | One-shot Compose service; pulls `LLM_MODEL` and `EMBEDDING_MODEL` from `.env` |
| LangSmith | Traces for chat and ingestion, tagged with tenant, scores, and abstain |
| Ragas | Offline scores for faithfulness, answer relevancy, context precision, and abstain accuracy |

## Request paths

### Ask a question

1. The client authenticates with a JWT containing `tenant_id` and `role`.
2. `POST /api/v1/chat` accepts the question.
3. The LangChain retriever embeds the question with `nomic-embed-text` and runs the tenant-scoped cosine search.
4. Chunks below `RETRIEVAL_SIMILARITY_THRESHOLD` are dropped.
5. If no chunks remain, the chain returns the abstain message and does not call `qwen3:4b`.
6. Otherwise the chain fills the system prompt with the retrieved text and asks `qwen3:4b` for an answer.
7. The API returns `answer`, `abstained`, and source references (`document_id`, `chunk_id`, filename, score, excerpt).
8. LangSmith stores the run with `tenant_id`, retrieval scores, and `abstained`.

### Document ingestion

1. An authenticated agent or admin uploads a document.
2. Metadata is stored with status `pending` and the file is written to storage. If `ingest_document.delay` fails after that commit, the document is marked `failed` and `error_message` records the enqueue error.
3. Celery task `ingest_document` parses the file (Docling for PDFs), splits the text into token windows of `CHUNK_SIZE` with `CHUNK_OVERLAP`, embeds each window with `OllamaEmbeddings`, deletes that document’s existing chunks, and inserts the new rows.
4. Status transitions: `pending` → `processing` → `ready` | `failed`. Retries leave the document `processing`. `failed` and `error_message` are written only on the last retry, or immediately when the file has no extractable text.
5. Embedding calls are traced in LangSmith with `document_id` and `tenant_id`.

### Evaluation

1. `eval/golden.json` lists questions, expected answers, expected filenames, and whether the system should abstain.
2. `python -m eval.run_ragas` runs the same chain as the API.
3. Ragas scores faithfulness, answer relevancy, and context precision on rows that should be answered.
4. Rows marked `should_abstain` must come back with `abstained: true` and no sources.
5. Any chunk whose `tenant_id` is not the fixture tenant fails the run.

## Tenant isolation

Every document and chunk row includes `tenant_id`. The LangChain retriever receives the tenant from the JWT and passes it into `Retriever.search`. Document reads use the same tenant. Application-level filtering is the baseline. PostgreSQL Row-Level Security remains a later hardening step.

## Design notes

- The API uses async SQLAlchemy (`AsyncSession` on psycopg 3), so database calls do not block the event loop. File writes and the Celery enqueue run in a worker thread for the same reason. The Celery worker and Alembic are synchronous and keep a sync engine on the same `DATABASE_URL`.
- Document lookups filter by `tenant_id` in SQL, so a document from another tenant is never loaded. Uploaded filenames are reduced to their base name before they are stored.
- Retrieved document text is untrusted. The system prompt tells the model to ignore instructions found inside the context.
- The JWT token route is a development reference. Production should use a managed identity provider or JWKS.
- Every search filters `document_chunks.tenant_id` and orders by cosine distance (`<=>`). A cosine HNSW index on `embedding` supports that order. On pgvector 0.8 or newer, the search enables iterative HNSW scan so the tenant filter still fills the limit.
- The embedding column is `vector(768)` for `nomic-embed-text`. If the database was created with `vector(1536)`, migration `002_embedding_hnsw` resizes the column, discards the old vectors, and marks those documents `failed`. Re-ingest them before search.
- LangSmith traces include retrieved excerpts. Keep the LangSmith project private and keep `LANGSMITH_API_KEY` out of git.
- Open WebUI talks to Ollama only. It does not call `POST /api/v1/chat`.
