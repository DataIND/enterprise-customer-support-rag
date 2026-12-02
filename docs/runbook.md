# Runbook

## Local startup

```bash
cp .env.example .env
# edit secrets and LLM key
docker compose up --build
alembic upgrade head   # if not run by startup
```

Compose pulls `LLM_MODEL` and `EMBEDDING_MODEL` into Ollama before the API and worker start. The first start waits while those models download. Defaults are `qwen3:4b` and `nomic-embed-text`.

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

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
  -F file=@./knowledge/faq.txt
```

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
| Chat or embed calls fail with model not found | `ollama-pull` logs; `LLM_MODEL` and `EMBEDDING_MODEL` in `.env` |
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
- Rotate `JWT_SECRET_KEY` and `LLM_API_KEY` if exposed
- Use distinct credentials per environment
