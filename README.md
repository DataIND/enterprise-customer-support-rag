# Enterprise Customer Support RAG Assistant

An AI-powered customer support assistant that uses **Retrieval-Augmented Generation (RAG)** to answer customer questions using trusted knowledge-base documents. Built with Python and FastAPI, the project demonstrates backend engineering, LLM integration, asynchronous processing, tenant isolation, and production-oriented system design.

## Overview

Traditional customer support systems often require customers to search documentation manually or wait for support agents. This project uses semantic retrieval and a Large Language Model (LLM) to generate context-aware answers grounded in relevant knowledge-base content.

A LangChain chain embeds the question, retrieves chunks for the caller’s tenant, and asks Ollama for a grounded answer. If nothing passes the similarity threshold, the chain returns an abstain message and does not call the chat model. The response includes source references. LangSmith records each run, and Ragas scores a fixed question set offline.

## Key Features

- **Retrieval-Augmented Generation:** A LangChain chain retrieves tenant-scoped chunks before generating an answer, and abstains when the evidence is too weak.
- **REST API:** FastAPI endpoints with request validation and OpenAPI documentation.
- **Document ingestion:** Upload and process knowledge-base documents asynchronously. Docling reads PDFs; text is split into token windows and embedded with `OllamaEmbeddings`.
- **Semantic search:** PostgreSQL with pgvector and a cosine HNSW index. The LangChain retriever calls the application’s tenant-scoped SQL and does not use LangChain’s default PGVector tables.
- **Background processing:** Celery and Redis for asynchronous ingestion tasks.
- **Authentication:** JWT-based authentication reference implementation.
- **Tenant isolation:** Scope document access and retrieval to the authenticated tenant.
- **Access control:** Role-based access control for protected operations.
- **Local LLM:** Ollama serves `qwen3:4b` for chat and `nomic-embed-text` (768 dimensions) for embeddings.
- **Tracing:** LangSmith records chat and ingestion runs with tenant, retrieval scores, and whether the chain abstained.
- **Evaluation:** A 53-question golden set scores retrieval (hit@1, MRR, abstain accuracy, tenant isolation) in a CI gate, and answers with Ragas (faithfulness, answer relevancy, context precision and recall). The similarity threshold is chosen from the data.
- **Demo UI:** A Streamlit app signs in as a tenant and role, asks questions with cited sources and latency, and uploads and lists documents. It is a client of the same API, so RBAC and tenant isolation apply to it.
- **Demo data:** `make seed` loads two fictional tenants through the API, so tenant isolation can be shown live.
- **Model playground:** Open WebUI (optional `playground` profile) talks to Ollama only. It does not call `POST /api/v1/chat`.
- **Containerization:** Docker and Docker Compose development environment.
- **Automated testing:** Pytest-based tests and CI workflow.
- **Operational documentation:** Architecture, threat model, runbook, and RAG evaluation guidance.

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| API framework | FastAPI |
| Data validation | Pydantic |
| Database | PostgreSQL |
| Vector search | pgvector |
| ORM and migrations | SQLAlchemy, Alembic |
| Background jobs | Celery |
| Message broker / cache | Redis |
| Orchestration | LangChain |
| Chat model | Ollama `ChatOllama` (`qwen3:4b`) |
| Embeddings | Ollama `OllamaEmbeddings` (`nomic-embed-text`) |
| PDF parsing | Docling |
| Tracing | LangSmith |
| Evaluation | Golden set, retrieval gate in CI, Ragas |
| Demo UI | Streamlit |
| Model playground | Open WebUI (optional) |
| Authentication | JWT reference implementation |
| Containers | Docker, Docker Compose |
| Testing | Pytest |
| CI | GitHub Actions |

The LangChain retriever calls `Retriever.search` for the JWT tenant. Chunks live in the application tables, not in LangChain’s default PGVector tables. LlamaIndex, LangGraph, Qdrant, Langfuse, LiteLLM, and MCP are not part of this runtime. CrewAI is a later option. MCP is a learning goal, not a runtime dependency.

PostgreSQL with pgvector is the only vector store. Qdrant is not enabled alongside it.

## Architecture

```text
                    Client / Support Agent
                              |
                              v
                     FastAPI Application
                              |
                  Authentication / RBAC
                              |
                              v
                    POST /api/v1/chat
                              |
                              v
                       RAG Service
                              |
                              v
                      LangChain chain
                              |
              +---------------+----------------+
              |                                |
              v                                v
     Tenant retriever                   ChatOllama qwen3:4b
     nomic-embed-text                   (skipped on abstain)
              |
              v
     Retriever.search(tenant_id)
              |
              v
     PostgreSQL + pgvector (cosine HNSW)
              |
              v
     Answer + sources, or abstain message
              |
              v
           LangSmith


        Document Upload API
                |
                v
        PostgreSQL metadata (pending)
                |
                v
        Celery worker <---- Redis
                |
                v
        Docling (PDF) / text reader
                |
                v
        Token windows + OllamaEmbeddings
                |
                v
        Delete prior chunks, insert new rows
                |
                v
           LangSmith
```

## Project Structure

```text
enterprise-customer-support-rag/
├── app/
│   ├── api/              # API routes and request handling
│   ├── core/             # Configuration and security
│   ├── db/               # Database setup and models
│   ├── rag/              # pgvector search, LangChain retriever and chain, Ollama models
│   ├── services/         # Runs the chain for a tenant; document upload workflow
│   └── tasks/            # Background ingestion
├── ui/
│   ├── streamlit_app.py  # Streamlit demo UI
│   ├── client.py         # Typed HTTP client for the API (UI and seed script)
│   ├── demo.py           # Demo tenant IDs and sample questions
│   └── Dockerfile        # Small UI image (Streamlit + httpx only)
├── scripts/
│   └── seed_demo.py      # Loads knowledge/demo/ through the API
├── knowledge/demo/       # Fictional support documents for two demo tenants
├── eval/
│   ├── golden.json       # 53 questions: answerable, cross-tenant, off-topic
│   ├── dataset.py        # Loads the golden set and checks it against the documents
│   ├── corpus.py         # Builds the evaluation database through the ingestion code
│   ├── retrieval.py      # Retrieval scorecard, threshold sweep, CI gate
│   ├── gate.json         # Quality floors checked in CI
│   └── run_ragas.py      # Full chain + Ragas answer scores
├── alembic/              # Database migrations
├── docs/
│   ├── architecture.md
│   ├── threat-model.md
│   ├── runbook.md
│   ├── roadmap.md
│   └── rag-evaluation.md
├── tests/                # Automated tests
├── .github/workflows/    # CI configuration
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── CONTRIBUTING.md
└── README.md
```

See `docs/architecture.md` for the request paths, tenant filter, and evaluation rules.

## Getting Started

### Prerequisites

- Python 3.11 or a compatible version specified by the project configuration
- Docker and Docker Compose
- PostgreSQL with the pgvector extension
- Redis
- Docker Compose, which starts Ollama and pulls the models named in `.env`

### 1. Clone the repository

```bash
git clone https://github.com/DataIND/enterprise-customer-support-rag.git
cd enterprise-customer-support-rag
```


### 2. Configure environment variables

```bash
cp .env.example .env
```

The defaults use local Ollama models: `qwen3:4b` for chat and `nomic-embed-text` for embeddings (768 dimensions). Application defaults, `.env.example`, and the Compose model pull all use those names. Change `LLM_MODEL`, `EMBEDDING_MODEL`, and `EMBEDDING_DIMENSIONS` together if you choose different models. Use a strong JWT secret and never commit real credentials.

### 3. Start the services and load the demo

```bash
make demo
```

`make demo` runs `docker compose up --build -d`, then `make seed`, which waits for the API, uploads the demo documents to two tenants, and waits until they are ingested. Without `make`, run `docker compose up --build -d` and then `python -m scripts.seed_demo`.

On startup, Compose pulls `LLM_MODEL` and `EMBEDDING_MODEL` from `.env` into the Ollama service before the API and worker start. The first run downloads the models and can take several minutes. Later runs reuse the `ollama` volume. If you change either model name, Compose runs the pull again.

| Service | URL |
|---|---|
| Streamlit UI | `http://localhost:8501` |
| API and Swagger UI | `http://localhost:8000/docs` |
| Open WebUI (optional, `make playground`) | `http://localhost:3000` |

Check the Compose configuration and required environment variables before starting the application.

### 4. Apply database migrations

The API container applies migrations during startup. To apply them manually, run:

```bash
alembic upgrade head
```

Ensure PostgreSQL is ready and the database has the required extensions before running migrations.

### 5. Access the API

When the application is running locally, the API documentation is available at:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Health endpoint: `http://localhost:8000/health`

The chat routes are under `/api/v1/chat`; inspect Swagger UI for request schemas and authentication requirements. Open WebUI (`http://localhost:3000`) is a separate Ollama interface and does not call these RAG routes.

## Demo

Open `http://localhost:8501`, pick a tenant and role in the sidebar, and sign in.

| Demo tenant | Documents | Try asking |
|---|---|---|
| Acme Cloud (SaaS) | Billing and refunds, account security, API limits and SLA | "How long do refunds take after I cancel?" |
| Globex Retail (e-commerce) | Returns, shipping and tracking, warranty | "How many days do I have to return an item?" |

Things to try:

- **Citations:** every answer lists its source files with similarity scores and excerpts, plus the round-trip time.
- **Abstaining:** ask Acme "Do you ship physical products to Canada?". Nothing in Acme's documents covers it, so the answer abstains and the model is not called.
- **Tenant isolation:** sign in as Globex and ask "What is the API rate limit on the Pro plan?". That answer exists only in Acme's documents, so Globex gets an abstain.
- **Roles:** `agent` and `admin` can upload; `viewer` can ask and see the document list but not upload. The API enforces this; the UI only hides the upload form.
- **Ingestion:** upload a `.txt`, `.md` or `.pdf` in the Documents tab and watch it move from `pending` to `ready`; the table refreshes itself while anything is in progress.

If every answer abstains with real Ollama models, the default threshold of 0.7 is too strict for your embedding model: `make eval-retrieval` prints the threshold that best separates answerable from should-abstain questions (see [Evaluation](#evaluation)).

The UI calls the API from the Streamlit server process with the user's JWT, so the token never reaches the browser. It does not import the `app` package or touch the database.

## Typical RAG Workflow

1. Authenticate the user and read `tenant_id` from the JWT.
2. Upload a knowledge-base document.
3. Store metadata as `pending` and enqueue ingestion. If the enqueue fails, mark the document `failed` and store the error.
4. Parse the file with Docling for PDFs, then split the text into token windows of `CHUNK_SIZE` and `CHUNK_OVERLAP`.
5. Embed each window with `OllamaEmbeddings` (`nomic-embed-text`).
6. Delete that document’s existing chunks and insert the new rows in PostgreSQL with pgvector.
7. Accept a customer question at `POST /api/v1/chat`.
8. Embed the question and run the tenant-scoped cosine search. Drop chunks below `RETRIEVAL_SIMILARITY_THRESHOLD`.
9. If no chunks remain, return the abstain message without calling `qwen3:4b`.
10. Otherwise fill the system prompt with the retrieved text and ask `qwen3:4b` for an answer.
11. Return `answer`, `abstained`, and source references.
12. Read the LangSmith trace, then score the golden set with `make eval-retrieval` and `make eval`.

## Example API Workflow

The local API workflow uses these routes:

| Operation | Request | Purpose |
|---|---|---|
| Authentication | `POST /api/v1/chat/token` | Obtain a development token |
| Document upload | `POST /api/v1/documents` | Add knowledge-base content |
| List documents | `GET /api/v1/documents?status=&limit=&offset=` | The tenant's documents, newest first |
| Ingestion status | `GET /api/v1/documents/{document_id}` | Track document processing |
| Ask a question | `POST /api/v1/chat` | Retrieve context and generate an answer |
| Health check | `GET /health` | Check application health |

Use the Swagger UI to inspect the actual endpoint paths, request schemas, and authentication requirements.

## Configuration

Use `.env.example` as the source of truth for supported configuration variables.

Typical configuration categories include:

- Application environment and log level
- Database connection
- Redis and Celery
- `OLLAMA_BASE_URL` (Ollama's native API, without `/v1`), `qwen3:4b` with thinking turned off, `nomic-embed-text`, model temperature, and request timeout
- Chunk size and chunk overlap, counted in tokens
- Retrieval top-k and similarity threshold
- JWT settings, and `AUTH_DEV_TOKEN_ENABLED` for the development token route the demo UI uses (set it to `false` outside local development)
- LangSmith tracing: `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` (see [Tracing](#tracing))

Upgrading from an older `.env`: `LLM_PROVIDER_BASE_URL` and `LLM_API_KEY` are no longer read. Replace them with `OLLAMA_BASE_URL=http://ollama:11434`. Compose already points the API and worker at the `ollama` service when the variable is missing.

Embedding output dimensions must match `EMBEDDING_DIMENSIONS` and the pgvector column. `nomic-embed-text` uses 768 dimensions. Migration `002_embedding_hnsw` adds a cosine HNSW index on `document_chunks.embedding`. Searches still filter by `tenant_id`. If an existing database was created with `vector(1536)`, that migration resizes the column to `vector(768)` and discards the old vectors; re-ingest those documents before search. Removing the local Postgres volume and starting clean is the other option.

## Tracing

LangSmith tracing is off by default. To turn it on, set these in `.env` and restart the API and worker:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your LangSmith API key>
LANGSMITH_PROJECT=customer-support-rag
```

Tracing runs only when `LANGSMITH_TRACING` is true **and** a key is set; with no key it logs a warning and stays off. The application passes that decision to LangSmith explicitly, so a `LANGSMITH_TRACING=true` left in your shell cannot switch tracing on by itself.

| Run | Records | Leaves out |
|---|---|---|
| `chat` (tags `chat`, `answered` or `abstained`) | Question, `tenant_id`, answer, source filenames and scores; metadata `abstained`, `retrieval_scores`, `top_score`, `source_count`. The chain's steps (`rag_answer`, retriever, prompt, `ChatOllama`) are nested under it. | The JWT, the database session |
| `embed_document_chunks` (tag `ingestion`) | `document_id`, `tenant_id`, `chunk_count`, vector count and dimensions | The document's text and the vectors |

Chat traces include the question and the retrieved excerpts, which may be customer data: keep the LangSmith project private and the key out of git. Queued runs are flushed when the API and Celery worker processes shut down. Tests always run with tracing off.

## Testing

Install the project with its development tools:

```bash
make install
```

Unit tests need no services. Integration tests run against a real PostgreSQL with pgvector; `make test-integration` starts the Compose database and runs everything:

```bash
make test         # unit tests; integration tests are skipped
make test-integration
make cov          # all tests with coverage, failing under 80%
```

Integration tests read `TEST_DATABASE_URL`. They create the database if it is missing and rebuild its schema from the Alembic migrations, so the database name must contain `test`. Ollama is replaced by deterministic fakes, so no model server is needed. They cover:

- migrations (upgrade, downgrade, HNSW index, 768-dimension column)
- tenant isolation in the search query and through the API
- the full flow: token, upload, ingestion, answer with sources, and abstain without calling the model
- re-ingestion replacing chunks, empty documents failing, and upload filenames that try to leave the upload folder
- the document list: tenant scoping, newest-first paging, status filter, and validation

The Streamlit UI is tested with Streamlit's `AppTest` against a fake API client (sign-in, answers with sources, abstain, roles, document table), and its HTTP client against a mock transport. The seed script is tested against an in-memory fake of the documents API.

CI runs lint, type checks and all tests against a `pgvector/pgvector:pg16` service. Do not use production credentials or production customer data in tests.

## Evaluation

`eval/golden.json` holds 53 questions over the demo documents: 35 answerable ones, each with a reference answer, the file that answers it and a verbatim quote from that file; 10 asked of the wrong tenant; and 8 off-topic. The 18 that are not answerable should abstain. The loader fails if a quote no longer appears in its file, so the set cannot drift from the documents.

Both evaluations rebuild a separate database (`EVAL_DATABASE_URL`, its name must contain `eval`) and index `knowledge/demo/` through the same ingestion code as the Celery worker. Start PostgreSQL and Ollama first (`make db`, and `docker compose up -d ollama ollama-pull`).

**Retrieval** needs only the embedding model, so it is fast and runs in CI:

```bash
make eval-retrieval
```

It prints hit@1 and MRR against the expected files, the answer rate and abstain accuracy at the configured `RETRIEVAL_SIMILARITY_THRESHOLD`, a threshold sweep, the threshold that best separates answerable from should-abstain questions, and any chunk returned from another tenant.

**Answers** run the whole chain, as `POST /api/v1/chat` does, and score them with Ragas:

```bash
pip install -e ".[eval]"
make eval
```

It reports abstain accuracy, answer rate, whether answers cite the expected file, p50 and p95 latency, and Ragas faithfulness, answer relevancy, context precision and context recall. The judge is any OpenAI-compatible endpoint (`EVAL_JUDGE_MODEL`, `EVAL_JUDGE_BASE_URL`); by default it is the local Ollama with `LLM_MODEL`. A larger judge than `qwen3:4b` gives steadier scores. `--no-ragas` skips the judge.

Results are written as JSON to `eval/results/` (git-ignored).

**CI gate.** The `retrieval-eval` job starts Ollama, pulls `nomic-embed-text` and runs the retrieval evaluation against `eval/gate.json`. It fails if any chunk crosses a tenant boundary or a metric drops below its floor. Floors are recorded from a real run with `make eval-record-gate` (each sits just under the observed value) and committed; CI also uploads a proposed `gate.proposed.json` with every run. Answer scores are reported, not gated: a small local judge is too noisy for a hard floor.

See [`docs/rag-evaluation.md`](docs/rag-evaluation.md) for the metrics and how to tune the threshold.

## Security Considerations

Security controls to implement and verify before production deployment include:

- Enforce tenant isolation for every document, chunk, and retrieval query.
- Validate uploaded file types, file sizes, and content.
- Keep secrets in a secret manager or secure deployment environment.
- Use a managed identity provider or validated JWT/JWKS configuration in production, and set `AUTH_DEV_TOKEN_ENABLED=false` so the development token route is off.
- Apply rate limits, request timeouts, and resource limits.
- Protect against prompt injection and malicious instructions in retrieved documents.
- Treat retrieved document content as untrusted input.
- Avoid logging API keys, access tokens, or sensitive customer information.
- Apply least-privilege database and service credentials.
- Define retention and deletion policies for documents, embeddings, and conversation data.
- Audit privileged operations and monitor failures.

Application-level tenant filtering is not equivalent to database-enforced isolation. Consider PostgreSQL Row-Level Security (RLS) or stronger database isolation where the threat model requires it.

## Production Readiness

This repository is intended as a **production-oriented engineering starter**, not a claim of production certification.

Before deploying to real customers, validate:

- Database migrations and rollback procedures
- Concurrent document ingestion and idempotency
- Reliable job delivery and retry behavior
- Transactional consistency between database writes and background jobs
- Tenant-isolation tests and authorization boundaries
- Retrieval thresholds and answer-grounding evaluation
- Prompt-injection defenses and output validation
- Rate limiting, quotas, and cost controls
- Structured logs, metrics, traces, and alerting
- Load, failure-recovery, and security testing
- Backup, restore, retention, and disaster-recovery procedures

Review `docs/` for the architecture, threat model, operational runbook, and RAG evaluation guidance.

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md) for the phase plan: evaluation with a CI gate, hybrid retrieval and reranking measured against it, observability and guardrails, then streaming.

## Future Enhancements

- Hybrid retrieval combining vector and keyword search
- Reranking with a dedicated reranker
- Document versioning and incremental re-indexing
- Streaming responses in the API and the Streamlit UI
- Conversation history with tenant-aware access control
- Human handoff to a support agent
- Feedback collection and answer-quality analytics
- Answer-quality regression runs in CI with a hosted judge
- OpenTelemetry tracing and operational dashboards
- PostgreSQL Row-Level Security
- Transactional outbox for reliable ingestion scheduling
- Support for multiple LLM and embedding providers

## Contributing

Contributions are welcome. Please read `CONTRIBUTING.md`, create a focused branch, add or update tests, and run the test suite before opening a pull request.

## License

This project is licensed under the MIT License. See `LICENSE` for details.

## Author

**Akash Jadhav**

Senior Python Backend Engineer | GenAI & RAG | FastAPI | LLM Applications | System Design

GitHub: `https://github.com/DataIND`

LinkedIn: `https://www.linkedin.com/in/akash-jadhav-087666b6/`
