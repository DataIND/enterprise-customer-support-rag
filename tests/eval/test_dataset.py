import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.dataset import Category, GoldenRow, load_golden
from ui.demo import DEMO_DOCS_DIR, DEMO_TENANTS


def test_golden_set_matches_the_demo_documents() -> None:
    golden = load_golden()  # raises if an evidence quote or file has drifted

    assert len(golden.rows) >= 50
    for tenant in DEMO_TENANTS:
        rows = [r for r in golden.rows if r.tenant == tenant.folder]
        categories = {r.category for r in rows}
        assert categories == set(Category), f"{tenant.folder} lacks a category"
        # Every document is the expected source of at least one question.
        files = {p.name for p in (DEMO_DOCS_DIR / tenant.folder).glob("*.md")}
        assert files == {s for r in rows for s in r.expected_sources}


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({"description": "t", "version": 1, "rows": rows}))
    return path


def _row(**overrides) -> dict:
    row = {
        "id": "r1",
        "tenant": "acme-cloud",
        "category": "answerable",
        "question": "How long is the reset link valid?",
        "reference": "30 minutes.",
        "expected_sources": ["account-security.md"],
        "evidence": "The reset link is valid for 30 minutes",
    }
    return row | overrides


def test_load_golden_accepts_a_valid_row(tmp_path: Path) -> None:
    golden = load_golden(_write(tmp_path, [_row()]))
    assert golden.rows[0].tenant_id == DEMO_TENANTS[0].tenant_id
    assert not golden.rows[0].should_abstain


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"evidence": "The reset link is valid for 45 minutes"}, "evidence not found"),
        ({"expected_sources": ["missing.md"]}, "does not exist"),
        ({"tenant": "initech"}, "unknown tenant"),
    ],
)
def test_load_golden_reports_drift(tmp_path: Path, overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_golden(_write(tmp_path, [_row(**overrides)]))


def test_load_golden_rejects_duplicate_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate ids"):
        load_golden(_write(tmp_path, [_row(), _row()]))


def test_answerable_rows_need_a_reference() -> None:
    with pytest.raises(ValidationError, match="need reference"):
        GoldenRow.model_validate(_row(reference=None))


def test_rows_that_abstain_have_no_reference() -> None:
    with pytest.raises(ValidationError, match="have no reference"):
        GoldenRow.model_validate(_row(category="off_topic"))
    row = GoldenRow.model_validate(
        _row(category="off_topic", reference=None, expected_sources=[], evidence=None)
    )
    assert row.should_abstain
