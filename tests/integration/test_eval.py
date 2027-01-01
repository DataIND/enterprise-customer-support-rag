"""Both evaluations end to end on PostgreSQL, with Ollama replaced by fakes."""

import json
from pathlib import Path

import pytest
from sqlalchemy import make_url

import app.tasks.ingestion as ingestion
from app.core.config import settings
from eval import retrieval, run_ragas
from eval.run_ragas import AnswerRecord
from tests.fakes import HashEmbeddings, RecordingChatModel

# Bag-of-words scores are far lower than a real model's; this separates them for the fakes.
FAKE_THRESHOLD = 0.125


@pytest.fixture
def eval_url(database_url: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A separate database, named like the test one, so the API tests keep theirs."""
    url = make_url(database_url)
    embeddings = HashEmbeddings()
    monkeypatch.setattr(ingestion, "get_embeddings", lambda: embeddings)
    return url.set(database=f"{url.database}_eval").render_as_string(hide_password=False)


def test_retrieval_eval_scores_and_gates(eval_url: str, tmp_path: Path) -> None:
    out, gate = tmp_path / "retrieval.json", tmp_path / "gate.json"
    args = ["--database-url", eval_url, "--output", str(out), "--threshold", str(FAKE_THRESHOLD)]

    assert retrieval.main([*args, "--write-gate", str(gate)], embeddings=HashEmbeddings()) == 0

    summary = json.loads(out.read_text())["summary"]
    assert summary["rows"] >= 50
    assert summary["tenant_violations"] == 0
    assert summary["hit_at_1"] > 0.7  # even bag-of-words ranks most expected files first
    floors = json.loads(gate.read_text())["floors"]
    assert set(floors) == set(retrieval.QUALITY_METRICS)

    # The same run passes its own gate; a much stricter threshold fails it.
    skip = [*args, "--skip-corpus", "--gate", str(gate)]
    assert retrieval.main(skip, embeddings=HashEmbeddings()) == 0
    strict = [
        "--database-url",
        eval_url,
        "--output",
        str(out),
        "--threshold",
        "0.9",
        "--skip-corpus",
        "--gate",
        str(gate),
    ]
    assert retrieval.main(strict, embeddings=HashEmbeddings()) == 1


def test_answer_eval_runs_the_chain(
    eval_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "RETRIEVAL_SIMILARITY_THRESHOLD", FAKE_THRESHOLD)
    judged: list[AnswerRecord] = []

    async def judge(record: AnswerRecord) -> float:
        judged.append(record)
        return 1.0

    out = tmp_path / "answers.json"
    code = run_ragas.main(
        [
            "--database-url",
            eval_url,
            "--output",
            str(out),
            "--ids",
            "acme-reset-link",
            "globex-canada",
            "acme-off-pizza",
            "globex-x-sso",
        ],
        embeddings=HashEmbeddings(),
        chat_model=RecordingChatModel(answer="The reset link is valid for 30 minutes."),
        scorers={"faithfulness": judge},
    )

    assert code == 0
    payload = json.loads(out.read_text())
    rows = {r["id"]: r for r in payload["rows"]}
    assert not rows["acme-reset-link"]["abstained"]
    assert rows["acme-off-pizza"]["abstained"]
    assert rows["globex-x-sso"]["abstained"]  # Acme's SSO page is not Globex's to cite
    cited = rows["acme-reset-link"]["cited"]
    assert {c["filename"] for c in cited} >= {"account-security.md"}
    assert len(cited[0]["content"]) > 280  # the judge gets whole chunks, not API excerpts
    assert payload["summary"]["tenant_violations"] == 0
    assert {r.id for r in judged} == {"acme-reset-link", "globex-canada"}
