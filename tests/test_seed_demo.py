"""The demo seed script, against an in-memory fake of the documents API."""

import itertools
import re
from pathlib import Path

import httpx
import pytest

from scripts.seed_demo import seed_tenant, wait_for_api, wait_for_ingestion
from ui.client import RagApiClient
from ui.demo import DEMO_DOCS_DIR, DEMO_TENANTS, DemoTenant

TENANT = DemoTenant("Test Co", "33333333-3333-4333-8333-333333333333", "test-co", ())


class FakeDocumentsApi:
    """Keeps uploaded documents; each GET of one moves it one step towards `final`."""

    def __init__(self, final: str = "ready") -> None:
        self.docs: dict[str, dict] = {}
        self.final = final
        self.ids = (f"00000000-0000-4000-8000-{n:012d}" for n in itertools.count(1))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            name = re.search(rb'filename="([^"]+)"', request.content).group(1).decode()
            doc = {
                "id": next(self.ids),
                "filename": name,
                "status": "pending",
                "tenant_id": TENANT.tenant_id,
                "error_message": None,
                "created_at": None,
                "updated_at": None,
            }
            self.docs[doc["id"]] = doc
            return httpx.Response(202, json=doc)
        if request.url.path == "/api/v1/documents":
            items = list(reversed(self.docs.values()))
            return httpx.Response(
                200, json={"items": items, "total": len(items), "limit": 100, "offset": 0}
            )
        doc = self.docs[request.url.path.rsplit("/", 1)[1]]
        doc["status"] = {"pending": "processing", "processing": self.final}.get(
            doc["status"], doc["status"]
        )
        return httpx.Response(200, json=doc)


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    folder = tmp_path / TENANT.folder
    folder.mkdir()
    (folder / "refunds.md").write_text("Refunds take 14 days.")
    (folder / "shipping.txt").write_text("Ships in 3 days.")
    return tmp_path


def _client(api: FakeDocumentsApi) -> RagApiClient:
    return RagApiClient("http://api.test", "tok", transport=httpx.MockTransport(api))


def test_uploads_every_file_then_skips_them_on_a_second_run(docs_dir: Path) -> None:
    api = FakeDocumentsApi()
    log: list[str] = []

    first = seed_tenant(_client(api), TENANT, docs_dir, log.append)
    second = seed_tenant(_client(api), TENANT, docs_dir, log.append)

    assert len(first) == 2
    assert second == []
    assert sorted(d["filename"] for d in api.docs.values()) == ["refunds.md", "shipping.txt"]
    assert "  = refunds.md (already pending)" in log


def test_a_failed_document_is_uploaded_again(docs_dir: Path) -> None:
    api = FakeDocumentsApi()
    seed_tenant(_client(api), TENANT, docs_dir, lambda _: None)
    next(d for d in api.docs.values() if d["filename"] == "refunds.md")["status"] = "failed"

    again = seed_tenant(_client(api), TENANT, docs_dir, lambda _: None)

    assert [api.docs[i]["filename"] for i in again] == ["refunds.md"]


def test_waits_until_every_document_is_ready(docs_dir: Path) -> None:
    api = FakeDocumentsApi()
    client = _client(api)
    ids = seed_tenant(client, TENANT, docs_dir, lambda _: None)
    sleeps: list[float] = []

    done = wait_for_ingestion(client, ids, timeout=60, log=lambda _: None, sleep=sleeps.append)

    assert [d.status for d in done] == ["ready", "ready"]
    assert len(sleeps) == 1  # pending -> processing, one pause, processing -> ready


def test_stops_waiting_at_the_timeout(docs_dir: Path) -> None:
    api = FakeDocumentsApi(final="processing")  # never finishes
    client = _client(api)
    ids = seed_tenant(client, TENANT, docs_dir, lambda _: None)
    now = iter(range(0, 1000, 10))
    log: list[str] = []

    done = wait_for_ingestion(
        client, ids, timeout=30, log=log.append, sleep=lambda _: None, clock=lambda: next(now)
    )

    assert [d.status for d in done] == ["processing", "processing"]
    assert log[-1] == "  ! 2 document(s) still processing after 30s"


def test_every_demo_tenant_has_documents_and_distinct_ids() -> None:
    assert len({t.tenant_id for t in DEMO_TENANTS}) == len(DEMO_TENANTS)
    for tenant in DEMO_TENANTS:
        files = list((DEMO_DOCS_DIR / tenant.folder).glob("*.md"))
        assert len(files) >= 3, tenant.folder
        assert tenant.sample_questions


def test_waits_for_the_api_to_come_up(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([False, False, True])
    monkeypatch.setattr(RagApiClient, "health", lambda self: next(answers))
    log: list[str] = []

    assert wait_for_api("http://api.test", timeout=60, log=log.append, sleep=lambda _: None)
    assert len(log) == 2


def test_gives_up_when_the_api_never_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RagApiClient, "health", lambda self: False)
    now = iter(range(0, 1000, 10))

    up = wait_for_api(
        "http://api.test",
        timeout=30,
        log=lambda _: None,
        sleep=lambda _: None,
        clock=lambda: next(now),
    )

    assert up is False
