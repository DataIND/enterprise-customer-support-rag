import math

import pytest

from eval.run_ragas import AnswerRecord, Cited, render, score_records, summarise

TENANT = "11111111-1111-4111-8111-111111111111"


def record(
    id: str,
    *,
    should_abstain: bool,
    abstained: bool,
    cited: str | None = None,
    latency_ms: float = 100.0,
) -> AnswerRecord:
    return AnswerRecord(
        id=id,
        tenant="acme-cloud",
        category="off_topic" if should_abstain else "answerable",
        question="q",
        reference=None if should_abstain else "ref",
        expected_sources=[] if should_abstain else ["a.md"],
        should_abstain=should_abstain,
        answer="I do not know." if abstained else "An answer.",
        abstained=abstained,
        cited=[Cited(filename=cited, score=0.8, tenant_id=TENANT, content="ctx")] if cited else [],
        latency_ms=latency_ms,
    )


@pytest.fixture
def records() -> list[AnswerRecord]:
    return [
        record("a1", should_abstain=False, abstained=False, cited="a.md", latency_ms=100),
        record("a2", should_abstain=False, abstained=False, cited="b.md", latency_ms=200),
        record("a3", should_abstain=False, abstained=True, latency_ms=300),
        record("o1", should_abstain=True, abstained=True, latency_ms=50),
        record("o2", should_abstain=True, abstained=False, cited="c.md", latency_ms=400),
    ]


def test_summary_without_a_judge(records: list[AnswerRecord]) -> None:
    summary = summarise(records)
    assert summary["abstain_accuracy"] == pytest.approx(3 / 5)
    assert summary["answer_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["false_answer_rate"] == pytest.approx(1 / 2)
    assert summary["source_hit_rate"] == pytest.approx(1 / 2)
    assert summary["latency_p50_ms"] == 200
    assert summary["latency_p95_ms"] == 400
    assert summary["judged_rows"] == 2  # a1 and a2: answerable and answered
    assert summary["faithfulness"] is None
    assert "o2 (off_topic): answered" in render(summary, records)


async def test_scores_only_answered_answerable_rows(records: list[AnswerRecord]) -> None:
    seen: list[str] = []

    async def judge(r: AnswerRecord) -> float:
        seen.append(r.id)
        return 0.5 if r.id == "a1" else 1.0

    await score_records(records, {"faithfulness": judge})
    assert seen == ["a1", "a2"]
    assert summarise(records)["faithfulness"] == pytest.approx(0.75)


async def test_a_failing_judge_is_recorded_and_the_run_goes_on(
    records: list[AnswerRecord],
) -> None:
    async def broken(r: AnswerRecord) -> float:
        if r.id == "a1":
            raise ValueError("bad JSON from judge")
        return math.nan

    async def fine(r: AnswerRecord) -> float:
        return 1.0

    await score_records(records, {"faithfulness": broken, "context_recall": fine})
    assert records[0].score_errors == {"faithfulness": "ValueError: bad JSON from judge"}
    assert records[1].score_errors == {"faithfulness": "judge returned no score"}
    summary = summarise(records)
    assert summary["faithfulness"] is None
    assert (summary["context_recall"], summary["context_recall_scored"]) == (1.0, 2)


def test_rows_that_errored_are_left_out_of_rates(records: list[AnswerRecord]) -> None:
    records[3].error = "ConnectError: Ollama is down"
    summary = summarise(records)
    assert summary["errors"] == 1
    assert summary["abstain_accuracy"] == pytest.approx(2 / 4)
    assert "o1: ConnectError" in render(summary, records)
