# Roadmap

The project is built in phases. Each phase ships as one reviewed pull request with tests, and leaves `main` working.

The later phases focus on what a production RAG service needs beyond "it answers": measured quality, retrieval that improves against those measurements, and the operational signals to run it.

| Phase | Theme | Status |
|---|---|---|
| 0 | Tooling: ruff, mypy, pre-commit, Makefile, CI lint and types | Done |
| 1 | Async database access; integration tests on real PostgreSQL + pgvector | Done |
| 2 | RAG pipeline on LangChain: `ChatOllama`, `OllamaEmbeddings`, tenant retriever, abstain gate | Done |
| 3 | LangSmith tracing for chat and ingestion, off by default | Done |
| 4 | Streamlit demo UI, document list endpoint, demo data and seed script | Done |
| 5 | Evaluation: golden set, Ragas, CI regression gate, threshold tuning | Next |
| 5b | Retrieval quality: hybrid search and reranking, measured against phase 5 | Planned |
| 6 | Observability, cost and latency, guardrails, rate limits | Planned |
| 7 | Streaming answers (SSE) in the API and the UI | Planned |
| 8 | Docs and release: ADRs, demo GIF, results table, `v1.0.0` | Planned |

## Phase 5: Evaluation

- `eval/golden.json`: 30 to 50 questions over the demo knowledge base, with expected answers, expected source files, and `should_abstain` rows (off-topic questions and other tenants' questions).
- `eval/run_ragas.py`: runs the same chain as the API and reports faithfulness, answer relevancy, context precision and recall, abstain accuracy, and p50 and p95 latency. Results are written to `eval/results/` as JSON.
- Retrieval metrics without an LLM judge: hit rate and MRR against the expected source files.
- Pick `RETRIEVAL_SIMILARITY_THRESHOLD` from the score distribution of answerable and should-abstain questions, instead of the current guess of 0.7.
- CI gate: a small eval subset runs on pull requests with deterministic retrieval checks; the build fails if hit rate or abstain accuracy drops below the committed baseline.

Done when: one command prints a scorecard, the baseline is committed, and the threshold is justified by data.

## Phase 5b: Retrieval quality

- Hybrid search: PostgreSQL full-text search (`tsvector`, GIN index) alongside pgvector, merged with Reciprocal Rank Fusion. Both stay tenant-scoped in SQL.
- Reranking: a cross-encoder (for example `bge-reranker-base`) over the top candidates.
- `nomic-embed-text` task prefixes (`search_query:` and `search_document:`), which the model expects.
- A results table in the README: vector only, hybrid, hybrid plus rerank, each with the phase 5 metrics and p95 latency.

Done when: each change is kept or dropped based on the scorecard, and the README shows the numbers.

## Phase 6: Observability and guardrails

- Structured JSON logs with request ID and tenant (structlog).
- Prometheus `/metrics`: request latency, retrieval and LLM latency as separate histograms, tokens per request, abstain rate, ingestion outcomes.
- Rate limiting per tenant (slowapi) and LLM timeouts surfaced as clear errors.
- Upload checks by content (magic bytes), not only by extension.
- Prompt-injection checks on retrieved text, with tests.
- Load test (Locust) with results in the docs.

## Phase 7: Streaming

- `POST /api/v1/chat/stream` with Server-Sent Events: sources first, then answer tokens.
- Streamlit renders tokens as they arrive (`st.write_stream`).

## Phase 8: Docs and release

- Architecture decision records in `docs/adr/`: pgvector over a separate vector database, LangChain without its default PGVector tables, Celery for ingestion, Streamlit as an API client, the evaluation gate.
- README: demo GIF from a real Ollama run, badges, the results table, known limitations.
- `CHANGELOG.md` and a `v1.0.0` tag.

## Later options

Conversation memory with question rewriting, a small tool-calling step (for example an order-status lookup), PostgreSQL Row-Level Security, a transactional outbox for ingestion, and a React client against the same API.
