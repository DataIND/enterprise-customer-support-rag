"""Answer evaluation: run the full RAG chain on the golden set and score the answers.

For every golden question it calls ``RAGService.answer``, the code the chat endpoint
runs, and records the answer, the cited chunks and the latency. Scored without a judge:

- ``abstain_accuracy``: the chain abstained exactly on the rows that should abstain.
- ``answer_rate``: answerable rows the chain answered.
- ``source_hit_rate``: answered rows that cite the expected document.
- ``tenant_violations``: cited chunks from another tenant. Must be zero.
- ``latency_p50_ms`` / ``latency_p95_ms``: end to end, retrieval plus generation.

Scored by an LLM judge with Ragas, on answerable rows the chain answered:
faithfulness, answer relevancy, context precision and context recall. The judge is
any OpenAI-compatible endpoint; by default the local Ollama server and the chat model.

    pip install -e ".[eval]"
    python -m eval.run_ragas                  # chain + Ragas
    python -m eval.run_ragas --no-ragas       # chain only, no judge
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.db.models import DocumentChunk
from app.rag.providers import get_chat_model, get_embeddings
from app.services.rag import RAGService
from eval.corpus import build_corpus, check_eval_database
from eval.dataset import GoldenRow, load_golden
from eval.retrieval import DEFAULT_EVAL_DATABASE_URL, RESULTS_DIR

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


@dataclass
class Cited:
    filename: str
    score: float
    tenant_id: str
    content: str


@dataclass
class AnswerRecord:
    id: str
    tenant: str
    category: str
    question: str
    reference: str | None
    expected_sources: list[str]
    should_abstain: bool
    answer: str = ""
    abstained: bool = False
    cited: list[Cited] = field(default_factory=list)
    latency_ms: float = 0.0
    tenant_violation: bool = False
    error: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    score_errors: dict[str, str] = field(default_factory=dict)

    @property
    def contexts(self) -> list[str]:
        return [c.content for c in self.cited]

    @property
    def cites_expected_source(self) -> bool:
        return any(c.filename in self.expected_sources for c in self.cited)

    @property
    def judged(self) -> bool:
        """Ragas scores answers to answerable questions that the chain answered."""
        return not self.should_abstain and not self.abstained and self.error is None


# A scorer maps one answered record to a score between 0 and 1.
Scorer = Callable[[AnswerRecord], Awaitable[float]]


# ---------------------------------------------------------------- running the chain


async def answer_row(
    session: AsyncSession,
    row: GoldenRow,
    *,
    embeddings: Embeddings,
    chat_model: BaseChatModel,
) -> AnswerRecord:
    record = AnswerRecord(
        id=row.id,
        tenant=row.tenant,
        category=row.category.value,
        question=row.question,
        reference=row.reference,
        expected_sources=list(row.expected_sources),
        should_abstain=row.should_abstain,
    )
    service = RAGService(session, embeddings=embeddings, chat_model=chat_model)
    started = time.perf_counter()
    try:
        result = await service.answer(tenant_id=UUID(row.tenant_id), question=row.question)
    except Exception as exc:  # one failed row must not end the run
        record.error = f"{type(exc).__name__}: {exc}"
        return record
    record.latency_ms = (time.perf_counter() - started) * 1000
    record.answer = result.answer
    record.abstained = result.abstained

    # The API returns 280-character excerpts; the judge needs the whole chunk.
    ids = [source.chunk_id for source in result.sources]
    chunks = {}
    if ids:
        rows = await session.execute(
            select(DocumentChunk.id, DocumentChunk.tenant_id, DocumentChunk.content).where(
                DocumentChunk.id.in_(ids)
            )
        )
        chunks = {r.id: r for r in rows}
    for source in result.sources:
        chunk = chunks[source.chunk_id]
        record.cited.append(
            Cited(
                filename=source.filename,
                score=source.score,
                tenant_id=str(chunk.tenant_id),
                content=chunk.content,
            )
        )
    record.tenant_violation = any(c.tenant_id != row.tenant_id for c in record.cited)
    return record


async def run_chain(
    session_factory: async_sessionmaker[AsyncSession],
    rows: Sequence[GoldenRow],
    *,
    embeddings: Embeddings,
    chat_model: BaseChatModel,
    on_record: Callable[[AnswerRecord], None] | None = None,
) -> list[AnswerRecord]:
    records = []
    for row in rows:
        async with session_factory() as session:
            record = await answer_row(session, row, embeddings=embeddings, chat_model=chat_model)
        records.append(record)
        if on_record:
            on_record(record)
    return records


# ---------------------------------------------------------------- judging


async def score_records(records: Sequence[AnswerRecord], scorers: dict[str, Scorer]) -> None:
    """Score every judged record with every scorer; a failed score is kept as an error."""
    for record in records:
        if not record.judged:
            continue
        for name, scorer in scorers.items():
            try:
                value = float(await scorer(record))
            except Exception as exc:  # a judge that returns bad JSON must not end the run
                record.score_errors[name] = f"{type(exc).__name__}: {exc}"
                continue
            if math.isnan(value):
                record.score_errors[name] = "judge returned no score"
            else:
                record.scores[name] = value


def ragas_scorers(
    *, model: str, base_url: str, api_key: str, embedding_model: str
) -> dict[str, Scorer]:
    """Build the four Ragas metrics against an OpenAI-compatible judge endpoint."""
    # Ragas sends usage analytics by default; an evaluation run should not.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise SystemExit(
            'Ragas is not installed. Run: pip install -e ".[eval]" (or use --no-ragas).'
        ) from exc

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    llm = llm_factory(model, provider="openai", client=client, temperature=0)
    ragas_embeddings: Any = embedding_factory("openai", model=embedding_model, client=client)

    faithfulness = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=ragas_embeddings)
    precision = ContextPrecisionWithReference(llm=llm)
    recall = ContextRecall(llm=llm)

    async def score_faithfulness(r: AnswerRecord) -> float:
        result = await faithfulness.ascore(
            user_input=r.question, response=r.answer, retrieved_contexts=r.contexts
        )
        return float(result.value)

    async def score_relevancy(r: AnswerRecord) -> float:
        result = await relevancy.ascore(user_input=r.question, response=r.answer)
        return float(result.value)

    async def score_precision(r: AnswerRecord) -> float:
        result = await precision.ascore(
            user_input=r.question, reference=r.reference or "", retrieved_contexts=r.contexts
        )
        return float(result.value)

    async def score_recall(r: AnswerRecord) -> float:
        result = await recall.ascore(
            user_input=r.question, retrieved_contexts=r.contexts, reference=r.reference or ""
        )
        return float(result.value)

    return {
        "faithfulness": score_faithfulness,
        "answer_relevancy": score_relevancy,
        "context_precision": score_precision,
        "context_recall": score_recall,
    }


# ---------------------------------------------------------------- summary


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)], 1)


def summarise(records: Sequence[AnswerRecord]) -> dict[str, Any]:
    ok = [r for r in records if r.error is None]
    answerable = [r for r in ok if not r.should_abstain]
    answered = [r for r in answerable if not r.abstained]
    latencies = [r.latency_ms for r in ok]
    summary: dict[str, Any] = {
        "rows": len(records),
        "errors": len(records) - len(ok),
        "abstain_accuracy": _mean([float(r.abstained == r.should_abstain) for r in ok]),
        "answer_rate": _mean([float(not r.abstained) for r in answerable]),
        "false_answer_rate": _mean([float(not r.abstained) for r in ok if r.should_abstain]),
        "source_hit_rate": _mean([float(r.cites_expected_source) for r in answered]),
        "tenant_violations": sum(r.tenant_violation for r in records),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "judged_rows": sum(r.judged for r in records),
    }
    for metric in RAGAS_METRICS:
        values = [r.scores[metric] for r in records if metric in r.scores]
        summary[metric] = _mean(values)
        summary[f"{metric}_scored"] = len(values)
    return summary


def render(summary: dict[str, Any], records: Sequence[AnswerRecord]) -> str:
    def fmt(value: Any) -> str:
        return "   n/a" if value is None else f"{value:6.3f}"

    lines = [
        "Answer evaluation",
        f"  rows {summary['rows']}, errors {summary['errors']}, judged {summary['judged_rows']}",
        "",
        f"  abstain accuracy    {fmt(summary['abstain_accuracy'])}",
        f"  answer rate         {fmt(summary['answer_rate'])}   answerable rows answered",
        f"  false answer rate   {fmt(summary['false_answer_rate'])}   should-abstain rows answered",
        f"  source hit rate     {fmt(summary['source_hit_rate'])}   answers citing the "
        "expected document",
        f"  tenant violations   {summary['tenant_violations']:6d}",
        f"  latency p50 / p95   {summary['latency_p50_ms'] or 0:6.0f} / "
        f"{summary['latency_p95_ms'] or 0:.0f} ms",
    ]
    if any(summary[f"{m}_scored"] for m in RAGAS_METRICS):
        lines += ["", "  Ragas (judged rows)"]
        lines += [
            f"  {m:<19} {fmt(summary[m])}   ({summary[f'{m}_scored']} scored)"
            for m in RAGAS_METRICS
        ]
    wrong = [r for r in records if r.error is None and r.abstained != r.should_abstain]
    if wrong:
        lines += ["", "  wrong answer/abstain decision:"]
        lines += [
            f"    {r.id} ({r.category}): {'abstained' if r.abstained else 'answered'}"
            for r in wrong
        ]
    failed = [r for r in records if r.error]
    if failed:
        lines += ["", "  errors:"] + [f"    {r.id}: {r.error}" for r in failed]
    return "\n".join(lines)


def write_results(
    path: Path, summary: dict[str, Any], records: Sequence[AnswerRecord], meta: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "answers",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **meta,
        "summary": summary,
        "rows": [asdict(r) for r in records],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- entry point


async def evaluate(
    database_url: str,
    rows: Sequence[GoldenRow],
    *,
    embeddings: Embeddings,
    chat_model: BaseChatModel,
    scorers: dict[str, Scorer],
    progress: bool = True,
) -> list[AnswerRecord]:
    engine = create_async_engine(database_url, poolclass=NullPool)

    def report(record: AnswerRecord) -> None:
        if progress:
            state = "error" if record.error else "abstained" if record.abstained else "answered"
            print(f"  {record.id:<32} {state:<9} {record.latency_ms:7.0f} ms", flush=True)

    try:
        factory = async_sessionmaker(engine, expire_on_commit=False)
        records = await run_chain(
            factory, rows, embeddings=embeddings, chat_model=chat_model, on_record=report
        )
    finally:
        await engine.dispose()
    if scorers:
        print(f"Judging {sum(r.judged for r in records)} answers...", flush=True)
        await score_records(records, scorers)
    return records


def main(
    argv: Sequence[str] | None = None,
    *,
    embeddings: Embeddings | None = None,
    chat_model: BaseChatModel | None = None,
    scorers: dict[str, Scorer] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Run the RAG chain and score its answers.")
    parser.add_argument(
        "--database-url",
        default=os.environ.get("EVAL_DATABASE_URL", DEFAULT_EVAL_DATABASE_URL),
        help="evaluation database; it is reset, so its name must contain 'eval'",
    )
    parser.add_argument("--skip-corpus", action="store_true", help="reuse the indexed corpus")
    parser.add_argument("--ids", nargs="+", help="only these golden row ids")
    parser.add_argument("--limit", type=int, help="only the first N rows")
    parser.add_argument("--no-ragas", action="store_true", help="skip the LLM judge")
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("EVAL_JUDGE_MODEL", settings.LLM_MODEL),
        help="judge model name (default: EVAL_JUDGE_MODEL, else LLM_MODEL)",
    )
    parser.add_argument(
        "--judge-base-url",
        default=os.environ.get("EVAL_JUDGE_BASE_URL", f"{settings.OLLAMA_BASE_URL.rstrip('/')}/v1"),
        help="OpenAI-compatible endpoint of the judge (default: Ollama's /v1)",
    )
    parser.add_argument(
        "--judge-embedding-model",
        default=os.environ.get("EVAL_JUDGE_EMBEDDING_MODEL", settings.EMBEDDING_MODEL),
    )
    parser.add_argument("--output", type=Path, help="results JSON (default eval/results/)")
    args = parser.parse_args(argv)

    check_eval_database(args.database_url)
    rows = load_golden().rows
    if args.ids:
        unknown = set(args.ids) - {row.id for row in rows}
        if unknown:
            parser.error(f"unknown golden ids: {sorted(unknown)}")
        rows = [row for row in rows if row.id in args.ids]
    if args.limit:
        rows = rows[: args.limit]

    if scorers is None:
        scorers = (
            {}
            if args.no_ragas
            else ragas_scorers(
                model=args.judge_model,
                base_url=args.judge_base_url,
                # Ollama ignores the key; a hosted judge reads it from the environment.
                api_key=os.environ.get("EVAL_JUDGE_API_KEY", "ollama"),
                embedding_model=args.judge_embedding_model,
            )
        )

    if not args.skip_corpus:
        chunks = build_corpus(args.database_url)
        print(f"Indexed the demo corpus with {settings.EMBEDDING_MODEL}: {chunks}")

    print(f"Answering {len(rows)} questions with {settings.LLM_MODEL}...", flush=True)
    records = asyncio.run(
        evaluate(
            args.database_url,
            rows,
            embeddings=embeddings or get_embeddings(),
            chat_model=chat_model or get_chat_model(),
            scorers=scorers,
        )
    )
    summary = summarise(records)
    print()
    print(render(summary, records))

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or RESULTS_DIR / f"answers-{stamp}.json"
    write_results(
        output,
        summary,
        records,
        {
            "chat_model": settings.LLM_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL,
            "threshold": settings.RETRIEVAL_SIMILARITY_THRESHOLD,
            "top_k": settings.RETRIEVAL_TOP_K,
            "judge_model": None if not scorers else args.judge_model,
        },
    )
    print(f"\nResults written to {output}")
    # Answer quality is reported, not gated: a small local judge is too noisy for a
    # hard floor. Tenant isolation is the exception.
    if summary["tenant_violations"]:
        print("FAILED: an answer cited another tenant's document.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
