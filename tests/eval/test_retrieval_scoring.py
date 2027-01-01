import json
import math
from pathlib import Path

import pytest

from eval.corpus import check_eval_database
from eval.retrieval import (
    QUALITY_METRICS,
    Hit,
    RowResult,
    check_gate,
    floor_for,
    rates_at,
    recommend_threshold,
    summarise,
)

TENANT = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"


def result(
    id: str, category: str, hits: list[tuple[str, float]], expected: str | None = None
) -> RowResult:
    return RowResult(
        id=id,
        tenant="acme-cloud",
        category=category,
        question="q",
        expected_sources=[expected] if expected else [],
        hits=[Hit(filename=f, score=s, tenant_id=TENANT) for f, s in hits],
        latency_ms=10.0,
    )


@pytest.fixture
def results() -> list[RowResult]:
    return [
        result("a1", "answerable", [("a.md", 0.80), ("b.md", 0.60)], expected="a.md"),
        result("a2", "answerable", [("b.md", 0.70), ("a.md", 0.65)], expected="a.md"),
        result("a3", "answerable", [("b.md", 0.55), ("c.md", 0.50)], expected="a.md"),
        result("x1", "cross_tenant", [("a.md", 0.45)]),
        result("o1", "off_topic", [("c.md", 0.30)]),
        result("o2", "off_topic", []),
    ]


def test_rank_and_ranking_metrics(results: list[RowResult]) -> None:
    assert [r.rank for r in results[:3]] == [1, 2, None]
    summary = summarise(results, threshold=0.5, top_k=5)
    assert summary.hit_at_1 == pytest.approx(1 / 3)
    assert summary.mrr == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert (summary.answerable, summary.should_abstain) == (3, 3)
    assert summary.tenant_violations == 0
    assert summary.by_category["off_topic"]["rows"] == 2


def test_answer_and_abstain_rates(results: list[RowResult]) -> None:
    # 0.5: all answerable rows answer; the cross-tenant row (0.45) and off-topic rows abstain.
    assert rates_at(results, 0.5) == (1.0, 1.0, 1.0)
    # 0.6: a3 (0.55) now abstains.
    answer_rate, abstain_accuracy, _ = rates_at(results, 0.6)
    assert answer_rate == pytest.approx(2 / 3)
    assert abstain_accuracy == 1.0
    # 0.4: the cross-tenant row (0.45) answers.
    assert rates_at(results, 0.4)[1] == pytest.approx(2 / 3)


def test_a_row_without_hits_always_abstains(results: list[RowResult]) -> None:
    assert results[-1].top_score < 0
    # At 0.0 every row with a hit answers; only o2, with none, still abstains.
    assert rates_at(results, 0.0)[1] == pytest.approx(1 / 3)


def test_recommended_threshold_is_centred_in_the_best_range(results: list[RowResult]) -> None:
    # Perfect separation for any threshold in (0.45, 0.55]: the centre is about 0.5.
    assert recommend_threshold(results) == pytest.approx(0.5025, abs=0.005)


def test_no_recommendation_without_both_groups(results: list[RowResult]) -> None:
    assert recommend_threshold(results[:3]) is None
    assert recommend_threshold(results[3:]) is None


def test_another_tenants_chunk_is_a_violation(results: list[RowResult]) -> None:
    results[0].hits.append(Hit(filename="z.md", score=0.1, tenant_id=OTHER))
    results[0].tenant_violation = True
    assert summarise(results, threshold=0.5, top_k=5).tenant_violations == 1


def test_gate_passes_and_fails(results: list[RowResult]) -> None:
    summary = summarise(results, threshold=0.5, top_k=5)
    assert check_gate(summary, {"floors": {"mrr": 0.45, "abstain_accuracy": None}}) == []
    failures = check_gate(summary, {"floors": {"hit_at_1": 0.5}})
    assert failures == ["hit_at_1 0.333 < floor 0.50"]

    summary.tenant_violations = 1
    assert check_gate(summary, {}) == ["tenant_violations 1 > 0"]


def test_gate_fails_on_a_missing_metric_value(results: list[RowResult]) -> None:
    summary = summarise(results[3:], threshold=0.5, top_k=5)  # no answerable rows
    assert math.isnan(summary.mrr)
    assert check_gate(summary, {"floors": {"mrr": 0.1}}) == ["mrr nan < floor 0.10"]


@pytest.mark.parametrize(
    ("observed", "floor"), [(0.9095, 0.85), (0.8286, 0.80), (0.82, 0.80), (1.0, 0.95), (0.01, 0.0)]
)
def test_recorded_floor_sits_under_the_observed_value(observed: float, floor: float) -> None:
    assert floor_for(observed) == pytest.approx(floor)


def test_only_an_eval_database_is_reset() -> None:
    check_eval_database("postgresql+psycopg://u:p@localhost/rag_eval")
    with pytest.raises(ValueError, match="must contain 'eval'"):
        check_eval_database("postgresql+psycopg://u:p@localhost/rag")


def test_committed_gate_names_every_quality_metric() -> None:
    gate = json.loads((Path(__file__).resolve().parents[2] / "eval" / "gate.json").read_text())
    assert set(gate["floors"]) == set(QUALITY_METRICS)
    assert gate["max_tenant_violations"] == 0
