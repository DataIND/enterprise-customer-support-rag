# Contributing

Thanks for improving the Enterprise Customer Support RAG Assistant.

## Development setup

1. Copy `.env.example` to `.env` and set local secrets (never commit real credentials).
2. Prefer Docker Compose for PostgreSQL (pgvector), Redis, and Ollama. The first start pulls the models named by `LLM_MODEL` and `EMBEDDING_MODEL`:

   ```bash
   docker compose up --build
   ```

3. For local Python development:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   alembic upgrade head
   uvicorn app.main:app --reload
   celery -A app.tasks.celery_app.celery_app worker --loglevel=INFO
   ```

## Checks

Install the dev tools and git hooks once:

```bash
make install
```

Before opening a pull request, run lint, type checks and all tests. This starts the Compose database for the integration tests:

```bash
make check
```

Integration tests live in `tests/integration/` and need `TEST_DATABASE_URL` (the Makefile sets it to a `rag_test` database on the Compose Postgres). They reset that database, so never point it at one you care about.

Keep tests free of production credentials and customer data.

`make format` fixes lint issues and formats the code. Run `make help` to list every target.


## Coding guidelines

- Enforce tenant isolation on every document, chunk, and retrieval path.
- Prefer small, focused PRs with clear rationale.
- Update `docs/` when architecture, threats, or operations change.
- Do not log API keys, JWTs, or sensitive customer content.

## Pull requests

- Describe the problem and the approach.
- Note any new environment variables.
- Include test coverage for new behavior when practical.
