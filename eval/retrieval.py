"""Retrieval evaluation: ranking quality, the abstain threshold, and tenant isolation.

Needs PostgreSQL and the embedding model only, no chat model, so it is fast enough
for CI. For each golden question it runs the production ``TenantRetriever`` with the
threshold turned off, records the ranked sources and their scores, then computes:

- ``hit_at_1`` and ``mrr``: is the expected document ranked first (answerable rows).
- ``answer_rate``: answerable rows whose best chunk clears the threshold, so the API
  would answer instead of abstaining.
- ``abstain_accuracy``: rows that should abstain whose best chunk stays below it.
- ``tenant_violations``: retrieved chunks from another tenant. Must be zero.

It also sweeps the threshold and recommends the value that best separates the two
groups, and can check or record a gate file (``eval/gate.json``) for CI.

    python -m eval.retrieval                      # scorecard
    python -m eval.retrieval --gate eval/gate.json
    python -m eval.retrieval --write-gate eval/gate.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.embeddings import Embeddings
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.rag.providers import get_embeddings
from app.rag.retriever import TenantRetriever
from eval.corpus import build_corpus, check_eval_database
from eval.dataset import Category, GoldenRow, load_golden

DEFAULT_EVAL_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/rag_eval"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
QUALITY_METRICS = ("hit_at_1", "mrr", "answer_rate", "abstain_accuracy")
# Recorded floors sit a little under the observed value, on a 0.05 grid.
GATE_TOLERANCE = 0.02


@dataclass
class Hit:
    filename: str
    score: float
    tenant_id: str


@dataclass
class RowResult:
    id: str
    tenant: str
    category: str
    question: str
    expected_sources: list[str]
    hits: list[Hit]
    latency_ms: float
    tenant_violation: bool = False

    @property
    def should_abstain(self) -> bool:
        return self.category != Category.ANSWERABLE

    @property
    def top_score(self) -> float:
        return self.hits[0].score if self.hits else -1.0

    @property
    def rank(self) -> int | None:
        """1-based rank of the first expected document, or None if it was not retrieved."""
        for position, hit in enumerate(self.hits, start=1):
            if hit.filename in self.expected_sources:
                return position
        return None


@dataclass
class Summary:
    rows: int
    answerable: int
    should_abstain: int
    top_k: int
    threshold: float
    hit_at_1: float
    mrr: float
    answer_rate: float
    abstain_accuracy: float
    balanced_accuracy: float
    tenant_violations: int
    latency_p50_ms: float
    latency_p95_ms: float
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------- scoring


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def answers(result: RowResult, threshold: float) -> bool:
    """The API answers when at least one chunk clears the threshold, like the chain."""
    return result.top_score >= threshold


def rates_at(results: Sequence[RowResult], threshold: float) -> tuple[float, float, float]:
    """Return (answer_rate, abstain_accuracy, balanced_accuracy) at a threshold."""
    answerable = [r for r in results if not r.should_abstain]
    abstain = [r for r in results if r.should_abstain]
    answer_rate = _mean([float(answers(r, threshold)) for r in answerable])
    abstain_accuracy = _mean([float(not answers(r, threshold)) for r in abstain])
    return answer_rate, abstain_accuracy, _mean([answer_rate, abstain_accuracy])


def summarise(results: Sequence[RowResult], *, threshold: float, top_k: int) -> Summary:
    answerable = [r for r in results if not r.should_abstain]
    answer_rate, abstain_accuracy, balanced = rates_at(results, threshold)
    by_category: dict[str, dict[str, float]] = {}
    for category in Category:
        rows = [r for r in results if r.category == category]
        if not rows:
            continue
        correct = [answers(r, threshold) != r.should_abstain for r in rows]
        by_category[category.value] = {
            "rows": len(rows),
            "correct": _mean([float(c) for c in correct]),
            "mean_top_score": _mean([r.top_score for r in rows]),
        }
    latencies = [r.latency_ms for r in results]
    return Summary(
        rows=len(results),
        answerable=len(answerable),
        should_abstain=len(results) - len(answerable),
        top_k=top_k,
        threshold=threshold,
        hit_at_1=_mean([float(r.rank == 1) for r in answerable]),
        mrr=_mean([1 / r.rank if r.rank else 0.0 for r in answerable]),
        answer_rate=answer_rate,
        abstain_accuracy=abstain_accuracy,
        balanced_accuracy=balanced,
        tenant_violations=sum(r.tenant_violation for r in results),
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        by_category=by_category,
    )


def recommend_threshold(results: Sequence[RowResult], step: float = 0.005) -> float | None:
    """The threshold with the best balanced accuracy, centred in its widest best range.

    Centring keeps the most margin on both sides, so a small shift in scores (a new
    model build, a reworded document) is least likely to flip a decision.
    """
    if not any(r.should_abstain for r in results) or all(r.should_abstain for r in results):
        return None
    grid = [round(i * step, 6) for i in range(int(1 / step) + 1)]
    balanced = [rates_at(results, t)[2] for t in grid]
    best = max(balanced)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate([*balanced, -1.0]):
        if value == best and start is None:
            start = i
        elif value != best and start is not None:
            runs.append((start, i - 1))
            start = None
    first, last = max(runs, key=lambda run: run[1] - run[0])
    return round((grid[first] + grid[last]) / 2, 3)


def sweep(results: Sequence[RowResult], thresholds: Sequence[float]) -> list[dict[str, float]]:
    table = []
    for threshold in thresholds:
        answer_rate, abstain_accuracy, balanced = rates_at(results, threshold)
        table.append(
            {
                "threshold": threshold,
                "answer_rate": answer_rate,
                "abstain_accuracy": abstain_accuracy,
                "balanced_accuracy": balanced,
            }
        )
    return table


# ---------------------------------------------------------------- gate


def check_gate(summary: Summary, gate: dict[str, Any]) -> list[str]:
    """Return one line per failed check; an empty list means the gate passes."""
    failures = []
    limit = gate.get("max_tenant_violations", 0)
    if summary.tenant_violations > limit:
        failures.append(f"tenant_violations {summary.tenant_violations} > {limit}")
    for metric, floor in (gate.get("floors") or {}).items():
        if floor is None:
            continue
        observed = getattr(summary, metric)
        if not observed >= floor:  # also fails on NaN
            failures.append(f"{metric} {observed:.3f} < floor {floor:.2f}")
    return failures


def floor_for(observed: float) -> float:
    # Rounded first, so 0.82 - 0.02 floors to 0.80 and not, through float error, 0.75.
    return max(0.0, math.floor(round((observed - GATE_TOLERANCE) * 20, 6)) / 20)


def gate_from(summary: Summary, recommended: float | None) -> dict[str, Any]:
    return {
        "description": (
            "Retrieval quality floors checked in CI by `python -m eval.retrieval --gate`. "
            "Recorded with `--write-gate` from a real run; each floor sits just under "
            "the observed value. Re-record after an intended change to the model, "
            "chunking, threshold or golden set."
        ),
        "top_k": summary.top_k,
        "max_tenant_violations": 0,
        "floors": {m: floor_for(getattr(summary, m)) for m in QUALITY_METRICS},
        "recorded": {
            "date": datetime.now(UTC).date().isoformat(),
            "embedding_model": settings.EMBEDDING_MODEL,
            "chunk_size": settings.CHUNK_SIZE,
            "threshold": summary.threshold,
            "recommended_threshold": recommended,
            "observed": {m: round(getattr(summary, m), 4) for m in QUALITY_METRICS},
        },
    }


# ---------------------------------------------------------------- running


async def evaluate_rows(
    session_factory: async_sessionmaker[AsyncSession],
    rows: Sequence[GoldenRow],
    embeddings: Embeddings,
    *,
    top_k: int,
) -> list[RowResult]:
    """Run the production retriever for every row, with the threshold turned off."""
    results = []
    for row in rows:
        async with session_factory() as session:
            retriever = TenantRetriever(
                session=session,
                tenant_id=UUID(row.tenant_id),
                embeddings=embeddings,
                top_k=top_k,
                threshold=-1.0,  # keep every hit; thresholds are applied afterwards
            )
            started = time.perf_counter()
            documents = await retriever.ainvoke(row.question)
            latency_ms = (time.perf_counter() - started) * 1000
        hits = [
            Hit(
                filename=d.metadata["filename"],
                score=float(d.metadata["score"]),
                tenant_id=d.metadata["tenant_id"],
            )
            for d in documents
        ]
        results.append(
            RowResult(
                id=row.id,
                tenant=row.tenant,
                category=row.category.value,
                question=row.question,
                expected_sources=list(row.expected_sources),
                hits=hits,
                latency_ms=latency_ms,
                tenant_violation=any(h.tenant_id != row.tenant_id for h in hits),
            )
        )
    return results


async def run(
    database_url: str,
    *,
    top_k: int,
    embeddings: Embeddings,
    rows: Sequence[GoldenRow],
) -> list[RowResult]:
    engine = create_async_engine(database_url, poolclass=NullPool)
    try:
        factory = async_sessionmaker(engine, expire_on_commit=False)
        return await evaluate_rows(factory, rows, embeddings, top_k=top_k)
    finally:
        await engine.dispose()


# ---------------------------------------------------------------- report


def render(summary: Summary, results: Sequence[RowResult], recommended: float | None) -> str:
    lines = [
        "Retrieval evaluation",
        f"  rows {summary.rows} ({summary.answerable} answerable, "
        f"{summary.should_abstain} should abstain), top_k {summary.top_k}, "
        f"threshold {summary.threshold:.3f}",
        "",
        f"  hit@1               {summary.hit_at_1:6.3f}",
        f"  MRR                 {summary.mrr:6.3f}",
        f"  answer rate         {summary.answer_rate:6.3f}   answerable rows that clear the "
        "threshold",
        f"  abstain accuracy    {summary.abstain_accuracy:6.3f}   should-abstain rows that "
        "stay below it",
        f"  balanced accuracy   {summary.balanced_accuracy:6.3f}",
        f"  tenant violations   {summary.tenant_violations:6d}",
        f"  latency p50 / p95   {summary.latency_p50_ms:6.0f} / {summary.latency_p95_ms:.0f} ms",
        "",
        "  by category         rows  correct  mean top score",
    ]
    for category, values in summary.by_category.items():
        lines.append(
            f"  {category:<18}  {values['rows']:4.0f}  {values['correct']:7.3f}  "
            f"{values['mean_top_score']:14.3f}"
        )

    answerable = [r.top_score for r in results if not r.should_abstain]
    abstain = [r.top_score for r in results if r.should_abstain]
    if answerable and abstain:
        lines += [
            "",
            "  top score           min     median  max",
            f"  answerable          {min(answerable):.3f}   {statistics.median(answerable):.3f}"
            f"   {max(answerable):.3f}",
            f"  should abstain      {min(abstain):.3f}   {statistics.median(abstain):.3f}"
            f"   {max(abstain):.3f}",
            f"  recommended threshold: {recommended:.3f}"
            if recommended is not None
            else "  recommended threshold: n/a",
        ]

    grid = sorted({round(0.3 + 0.05 * i, 2) for i in range(13)} | {summary.threshold})
    lines += ["", "  threshold  answer rate  abstain acc  balanced"]
    for entry in sweep(results, grid):
        mark = " <- configured" if entry["threshold"] == summary.threshold else ""
        lines.append(
            f"  {entry['threshold']:9.3f}  {entry['answer_rate']:11.3f}  "
            f"{entry['abstain_accuracy']:11.3f}  {entry['balanced_accuracy']:8.3f}{mark}"
        )

    misses = [r for r in results if not r.should_abstain and r.rank != 1]
    wrong = [r for r in results if answers(r, summary.threshold) == r.should_abstain]
    if misses:
        lines += ["", "  expected document not ranked first:"]
        lines += [
            f"    {r.id}: got {r.hits[0].filename if r.hits else '-'} ({r.top_score:.3f}), "
            f"expected {', '.join(r.expected_sources)} at rank {r.rank or '-'}"
            for r in misses
        ]
    if wrong:
        lines += ["", f"  wrong answer/abstain decision at threshold {summary.threshold:.3f}:"]
        lines += [
            f"    {r.id} ({r.category}): top score {r.top_score:.3f} "
            f"({r.hits[0].filename if r.hits else '-'})"
            for r in wrong
        ]
    return "\n".join(lines)


def write_results(
    path: Path, summary: Summary, results: Sequence[RowResult], recommended: float | None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "retrieval",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_model": settings.EMBEDDING_MODEL,
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "recommended_threshold": recommended,
        "summary": asdict(summary),
        "rows": [
            {
                **asdict(r),
                "top_score": r.top_score,
                "rank": r.rank,
                "answers": answers(r, summary.threshold),
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None, *, embeddings: Embeddings | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score retrieval and the abstain threshold.")
    parser.add_argument(
        "--database-url",
        default=os.environ.get("EVAL_DATABASE_URL", DEFAULT_EVAL_DATABASE_URL),
        help="evaluation database; it is reset, so its name must contain 'eval'",
    )
    parser.add_argument("--top-k", type=int, default=settings.RETRIEVAL_TOP_K)
    parser.add_argument("--threshold", type=float, default=settings.RETRIEVAL_SIMILARITY_THRESHOLD)
    parser.add_argument("--gate", type=Path, help="fail (exit 1) if this gate file is not met")
    parser.add_argument("--write-gate", type=Path, help="record floors from this run")
    parser.add_argument("--output", type=Path, help="results JSON (default eval/results/)")
    parser.add_argument(
        "--skip-corpus",
        action="store_true",
        help="reuse the corpus already in the evaluation database",
    )
    args = parser.parse_args(argv)

    check_eval_database(args.database_url)
    gate = json.loads(args.gate.read_text(encoding="utf-8")) if args.gate else None
    golden = load_golden()
    if not args.skip_corpus:
        chunks = build_corpus(args.database_url)
        print(f"Indexed the demo corpus with {settings.EMBEDDING_MODEL}: {chunks}")

    results = asyncio.run(
        run(
            args.database_url,
            top_k=args.top_k,
            embeddings=embeddings or get_embeddings(),
            rows=golden.rows,
        )
    )
    summary = summarise(results, threshold=args.threshold, top_k=args.top_k)
    recommended = recommend_threshold(results)
    print(render(summary, results, recommended))

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or RESULTS_DIR / f"retrieval-{stamp}.json"
    write_results(output, summary, results, recommended)
    print(f"\nResults written to {output}")

    if args.write_gate:
        gate = gate_from(summary, recommended)
        args.write_gate.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        print(f"Gate recorded in {args.write_gate}: {gate['floors']}")

    if gate is not None:
        recorded = gate.get("recorded") or {}
        if recorded and recorded.get("threshold") != summary.threshold:
            print(
                f"Note: the gate was recorded at threshold {recorded.get('threshold')}, "
                f"this run used {summary.threshold}."
            )
        if not any(v is not None for v in (gate.get("floors") or {}).values()):
            print(
                "Gate: no quality floors recorded yet (run with --write-gate); "
                "only tenant isolation is enforced."
            )
        failures = check_gate(summary, gate)
        if failures:
            print("Gate FAILED:\n  " + "\n  ".join(failures))
            return 1
        print("Gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
