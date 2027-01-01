# Runbook

## Local startup

```bash
cp .env.example .env
# set a strong JWT_SECRET_KEY; optionally turn on LangSmith tracing
make demo              # docker compose up --build -d, then load the demo documents
```

`make demo` starts the stack and runs `make seed`, which waits for the API, uploads `knowledge/demo/` to the two demo tenants, and waits for ingestion. Re-running it skips documents that are already loaded. The API container applies migrations on startup; run `alembic upgrade head` yourself only outside Compose.

Compose pulls `LLM_MODEL` and `EMBEDDING_MODEL` into Ollama before the API and worker start. The first start waits while those models download. Defaults are `qwen3:4b` and `nomic-embed-text`.

- Streamlit UI: http://localhost:8501 (sign in as a demo tenant)
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- Open WebUI model playground (optional): `make playground`, then http://localhost:3000

To run the UI outside Compose against a local API: `make ui` (it reads `RAG_API_URL`, default `http://localhost:8000`).

## Common operations

### Issue a development token

```bash
curl -s -X POST http://localhost:8000/api/v1/chat/token \
  -H 'Content-Type: application/json' \
  -d '{"role":"agent"}'
```

### Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F file=@./knowledge/demo/acme-cloud/billing-and-refunds.md
```

### List a tenant's documents

```bash
curl -s "http://localhost:8000/api/v1/documents?status=failed&limit=20" \
  -H "Authorization: Bearer $TOKEN"
```

Newest first. `status` filters by `pending`, `processing`, `ready` or `failed`; `limit` is 1 to 100 and `offset` pages through the rest.

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I reset my password?"}'
```

## Failure triage

| Symptom | Check |
|---|---|
| `/health` down | API container logs; port mapping |
| Document stuck `pending` | Celery worker + Redis connectivity |
| Document `failed` right after upload | `documents.error_message`; Redis if enqueue failed |
| Document `failed` | `documents.error_message`; file type support. Ingestion retries stay `processing` until the last attempt |
| Empty / abstained answers | Ingestion `ready`; similarity threshold; embeddings |
| Every answer abstains, even for questions the demo documents answer | Sources show the scores; if relevant chunks score below `RETRIEVAL_SIMILARITY_THRESHOLD` (0.7 by default), run `make eval-retrieval`, set it in `.env` to the recommended threshold, and restart the API |
| UI sidebar shows the API as not reachable | `docker compose ps api` (it must be healthy); `RAG_API_URL` for the `ui` service is `http://api:8000` inside Compose |
| UI sign-in returns "API error 404" | `AUTH_DEV_TOKEN_ENABLED` is false, so the development token route is off |
| `make seed` waits for the API, then fails | First start still pulling models: `docker compose logs -f ollama-pull`; re-run `make seed` once the API is healthy |
| Chat or embed calls fail with model not found | `ollama-pull` logs; `LLM_MODEL` and `EMBEDDING_MODEL` in `.env` |
| Chat or embed calls fail with connection refused or time out | `OLLAMA_BASE_URL` (no `/v1` suffix; `http://ollama:11434` inside Compose); raise `LLM_TIMEOUT_SECONDS` for slow CPUs |
| No runs appear in LangSmith | `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` set in `.env`; API or worker logs for "LANGSMITH_API_KEY is empty"; `LANGSMITH_PROJECT` matches the project you are viewing; restart after changing `.env` |
| Document `failed` after migration, error mentions 768 | Old vectors were discarded. Re-upload the file so it is embedded with `nomic-embed-text` |
| DB errors on migrate | PostgreSQL up; `vector` extension available |

## Migrations

```bash
alembic upgrade head
alembic downgrade -1
```

`002_embedding_hnsw` adds a cosine HNSW index on `document_chunks.embedding`. Search queries still filter by `tenant_id`.

`nomic-embed-text` uses 768 dimensions. If this database was created with `vector(1536)`, the upgrade resizes the column to `vector(768)` and discards the stored vectors. Affected documents are marked `failed` and must be re-ingested before search. Downgrade removes the index and does not restore the old vectors.

To recreate a local database instead, stop the stack and remove only the Postgres `pgdata` volume, then start again and re-upload the knowledge base. Leave the `ollama` volume in place so the pulled models stay cached.

## Safe secrets handling

- Never commit `.env`
- Rotate `JWT_SECRET_KEY` and `LANGSMITH_API_KEY` if exposed
- Use distinct credentials per environment

## Evaluation

| Symptom | Check |
|---|---|
| `Refusing to reset database` | `EVAL_DATABASE_URL` must name a database containing `eval`; it is dropped and rebuilt on every run |
| `Golden set does not match the documents` | A file in `knowledge/demo/` changed. Update the row's `evidence` quote (and answer) or restore the file |
| CI `retrieval-eval` fails with `tenant_violations` | Treat as a security bug: a search ran without the tenant predicate |
| CI `retrieval-eval` fails below a floor | Read the "expected document not ranked first" and "wrong decision" lists in the job log. If the drop is intended (new model, chunk size or threshold), download `gate.proposed.json` from the job artifacts, review it and commit it as `eval/gate.json` |
| `make eval` says Ragas is not installed | `pip install -e ".[eval]"`, or `--no-ragas` for the chain-only scores |
| Ragas scores missing, `score_errors` in the results JSON | The judge returned invalid JSON. Use a larger judge (`EVAL_JUDGE_MODEL`) |
