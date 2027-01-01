# RAG Evaluation

The assistant is measured on a fixed golden set, with two evaluations: one for retrieval
and one for answers. Retrieval runs in CI as a regression gate; answers are scored with
Ragas on demand.

## What is measured, and why

| Question | Metric | Evaluation |
|---|---|---|
| Is the right document ranked first? | **hit@1**, **MRR** against the expected file | retrieval |
| Does the system answer when the knowledge base has the answer? | **answer rate**: answerable rows whose best chunk clears the threshold | retrieval, answers |
| Does it refuse when it does not? | **abstain accuracy** on cross-tenant and off-topic rows | retrieval, answers |
| Can one tenant ever see another's text? | **tenant violations**: must be 0 | retrieval, answers |
| Does the answer stick to the retrieved text? | **faithfulness** (Ragas) | answers |
| Does it answer the question that was asked? | **answer relevancy** (Ragas) | answers |
| Were the useful chunks retrieved, and ranked high? | **context precision**, **context recall** against the reference answer (Ragas) | answers |
| Does the answer cite the right document? | **source hit rate** | answers |
| How long does a user wait? | **p50 / p95 latency** | both |

Answer rate and abstain accuracy pull against each other through one setting,
`RETRIEVAL_SIMILARITY_THRESHOLD`: lower it and more questions are answered, including
some that should not be; raise it and the assistant refuses more. Both are reported, with
their mean (balanced accuracy), so neither can be traded away unnoticed.

## The golden set

`eval/golden.json`, 53 rows over `knowledge/demo/` (six documents per tenant):

| Category | Rows | Expected behaviour |
|---|---|---|
| `answerable` | 35 | Answer from the expected file. Each row has a reference answer and a verbatim `evidence` quote from that file |
| `cross_tenant` | 10 | Abstain. Only the other tenant's documents answer it (for example Globex asked about API rate limits) |
| `off_topic` | 8 | Abstain. No document answers it |

`eval/dataset.py` validates the set on load: answerable rows need a reference, a source
and evidence; the others must have none; ids are unique; and every evidence quote must
still appear in its file. Editing a demo document without updating the golden set fails
the run and the unit tests.

Every document is the expected source of at least one question, so a document that stops
being retrievable shows up as a miss.

## Retrieval evaluation

```bash
make eval-retrieval        # python -m eval.retrieval
```

1. Resets `EVAL_DATABASE_URL` (the name must contain `eval`) and runs the migrations.
2. Indexes the demo documents with `index_document`, the function the Celery worker
   uses, so chunking and embeddings match production.
3. Runs the production `TenantRetriever` for every question with the threshold off,
   keeping the top-k scores.
4. Prints the scorecard, the score distribution per category, a threshold sweep, the
   recommended threshold, the questions whose expected file was not ranked first, and
   the questions that get the wrong answer/abstain decision.

It needs the embedding model but no chat model, so it takes seconds.

### Choosing the threshold

The recommended threshold is the one with the best balanced accuracy, taken from the
middle of the widest range of thresholds that achieve it, so small shifts in scores (a
reworded document, a new model build) are least likely to flip a decision. Set
`RETRIEVAL_SIMILARITY_THRESHOLD` to it and commit it with the scorecard.

The cross-tenant rows are the hard cases: "Can I pay in four instalments with Klarna?"
asked of Acme shares its vocabulary with Acme's billing page and can score close to it. If the sweep cannot separate the two
groups, a similarity threshold alone is not enough; that is the case for a reranker
(phase 5b).

## Answer evaluation

```bash
pip install -e ".[eval]"
make eval                  # python -m eval.run_ragas
```

Runs `RAGService.answer` (what `POST /api/v1/chat` calls) for every question, records the
answer, abstain flag, cited chunks and latency, then asks an LLM judge to score answered,
answerable rows with Ragas:

- **faithfulness**: share of the answer's claims supported by the retrieved chunks.
- **answer relevancy**: how well questions generated back from the answer match the
  original question (uses the judge's embeddings).
- **context precision**: whether chunks that support the reference answer rank high.
- **context recall**: share of the reference answer's claims found in the chunks.

The judge reads whole chunks, not the 280-character excerpts in the API response.

The judge is any OpenAI-compatible endpoint: by default Ollama's `/v1` with `LLM_MODEL`.
Judging a model with itself, and with a 4B model, is noisy; for numbers to report, use a
larger judge (`EVAL_JUDGE_MODEL=qwen3:8b`) or a hosted one (`EVAL_JUDGE_BASE_URL`,
`EVAL_JUDGE_API_KEY`). Ragas usage telemetry is turned off for these runs.

Useful flags: `--ids` to rerun a few rows, `--limit`, `--no-ragas` for the chain-only
scores, `--skip-corpus` to reuse the indexed database.

## CI regression gate

The `retrieval-eval` CI job starts PostgreSQL and Ollama, pulls `nomic-embed-text`, and
runs:

```bash
python -m eval.retrieval --gate eval/gate.json
```

It fails when:

- any retrieved chunk belongs to another tenant, or
- hit@1, MRR, answer rate or abstain accuracy falls below its floor in `eval/gate.json`.

Floors are recorded from a real run with `make eval-record-gate`; each sits at least 0.02
under the observed value, rounded down to 0.05, so run-to-run noise does not fail the
build but a real regression does. The job uploads its results and a proposed gate as
artifacts. Until floors are recorded, only tenant isolation is enforced.

To change the model, chunk size, threshold or golden set on purpose: run the evaluation,
review the scorecard, re-record the gate, and commit both in the same pull request.

Answer quality is reported, not gated: an LLM judge on CPU is slow and too noisy for a
hard floor in CI.

## Results

Each run writes JSON to `eval/results/` (git-ignored): the settings used, the summary,
and every row with its scores, ranks, answer and cited chunks.

## Failure modes to watch

- Hallucination when the threshold is too low: abstain accuracy drops, faithfulness drops.
- Over-abstention when it is too high: answer rate drops.
- Cross-tenant contamination: must be zero, gated in CI.
- Prompt injection through uploaded documents: not covered by this set yet (phase 6).
