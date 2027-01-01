"""The golden set: fixed questions with expected sources and reference answers."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from ui.demo import DEMO_DOCS_DIR, DEMO_TENANTS

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.json"
_SPACE = re.compile(r"\s+")


class Category(StrEnum):
    ANSWERABLE = "answerable"
    CROSS_TENANT = "cross_tenant"  # only another tenant's documents answer it
    OFF_TOPIC = "off_topic"  # no document answers it


class GoldenRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    tenant: str  # folder name under knowledge/demo, e.g. "acme-cloud"
    category: Category
    question: str
    reference: str | None
    expected_sources: list[str]
    evidence: str | None
    note: str | None = None

    @property
    def should_abstain(self) -> bool:
        return self.category is not Category.ANSWERABLE

    @property
    def tenant_id(self) -> str:
        return next(t.tenant_id for t in DEMO_TENANTS if t.folder == self.tenant)

    @model_validator(mode="after")
    def _consistent(self) -> GoldenRow:
        if self.category is Category.ANSWERABLE:
            if not (self.reference and self.expected_sources and self.evidence):
                raise ValueError(f"{self.id}: answerable rows need reference, sources, evidence")
        elif self.reference or self.expected_sources or self.evidence:
            raise ValueError(f"{self.id}: rows that should abstain have no reference or sources")
        return self


class GoldenSet(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    version: int
    rows: list[GoldenRow]


def normalise(text: str) -> str:
    """Compare text as read: Markdown bold markers dropped, whitespace collapsed."""
    return _SPACE.sub(" ", text.replace("**", "")).strip()


def load_golden(path: Path = GOLDEN_PATH, docs_dir: Path = DEMO_DOCS_DIR) -> GoldenSet:
    """Load the golden set and check it still matches the documents it is about."""
    golden = GoldenSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
    problems: list[str] = []
    ids = [row.id for row in golden.rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        problems.append(f"duplicate ids: {duplicates}")
    tenants = {t.folder for t in DEMO_TENANTS}
    for row in golden.rows:
        if row.tenant not in tenants:
            problems.append(f"{row.id}: unknown tenant {row.tenant!r}")
            continue
        for source in row.expected_sources:
            file = docs_dir / row.tenant / source
            if not file.is_file():
                problems.append(f"{row.id}: {row.tenant}/{source} does not exist")
            elif row.evidence and normalise(row.evidence) not in normalise(file.read_text()):
                problems.append(f"{row.id}: evidence not found in {row.tenant}/{source}")
    if problems:
        raise ValueError("Golden set does not match the documents:\n  " + "\n  ".join(problems))
    return golden
