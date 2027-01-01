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
| 5 | Evaluation: golden set, Ragas, CI regression gate, threshold tuning | Done |
| 5b | Retrieval quality: hybrid search and reranking, measured against phase 5 | Next |
| 6 | Observability, cost and latency, guardrails, rate limits | Planned |
| 7 | Streaming answers (SSE) in the API and the UI | Planned |
| 8 | Docs and release: ADRs, demo GIF, results table, `v1.0.0` | Planned |

## Phase 5: Evaluation

- `eval/golden.json`: 53 questions over the demo knowledge base (now six documents per tenant): 35 answerable with a reference answer, expected file and verbatim evidence; 10 cross-tenant and 8 off-topic that should abstain. The loader checks every quote against its file.
- `eval/retrieval.py`: hit@1, MRR, answer rate, abstain accuracy and tenant violations from the production retriever, with a threshold sweep and a recommended `RETRIEVAL_SIMILARITY_THRESHOLD`.
- `eval/run_ragas.py`: runs `RAGService` on every question and reports abstain accuracy, source hit rate, p50 and p95 latency, and Ragas faithfulness, answer relevancy, context precision and context recall. Results are written to `eval/results/` as JSON.
- CI gate: the `retrieval-eval` job runs the retrieval evaluation with the real embedding model (Ollama service container) and fails below the floors in `eval/gate.json` or on any cross-tenant chunk.
- Ingestion's parse, chunk and embed step is now `index_document`, shared by the Celery task and the evaluation corpus.

Status: done. To finish it on your machine: run `make eval-retrieval`, set `RETRIEVAL_SIMILARITY_THRESHOLD` to the recommended value, then `make eval-record-gate` and commit `eval/gate.json` and the new default, with the scorecard in the pull request.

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
