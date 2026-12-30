"""End-to-end API flow: token, upload, ingestion, and tenant-scoped answers."""

import uuid
from pathlib import Path

import httpx
from sqlalchemy import Engine, text

from app.core.config import settings
from app.rag.chain import ABSTAIN_MESSAGE
from tests.fakes import RecordingChatModel

REFUND_POLICY = (
    "Refund policy. Refunds are issued within 14 days of purchase. "
    "To request a refund, contact billing support with your order number."
)


async def _login(client: httpx.AsyncClient, tenant_id: uuid.UUID, role: str = "agent") -> dict:
    response = await client.post(
        "/api/v1/chat/token", json={"tenant_id": str(tenant_id), "role": role}
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


async def _upload(
    client: httpx.AsyncClient, headers: dict, name: str = "refunds.txt", body: str = REFUND_POLICY
) -> dict:
    response = await client.post(
        "/api/v1/documents",
        headers=headers,
        files={"file": (name, body.encode(), "text/plain")},
    )
    assert response.status_code == 202, response.text
    return response.json()


async def _ask(client: httpx.AsyncClient, headers: dict, question: str) -> dict:
    response = await client.post("/api/v1/chat", headers=headers, json={"question": question})
    assert response.status_code == 200, response.text
    return response.json()


async def test_upload_ingest_and_answer_with_sources(
    client: httpx.AsyncClient, llm: RecordingChatModel
) -> None:
    tenant = uuid.uuid4()
    headers = await _login(client, tenant)

    uploaded = await _upload(client, headers)
    assert uploaded["status"] == "pending"
    assert uploaded["tenant_id"] == str(tenant)

    status = await client.get(f"/api/v1/documents/{uploaded['id']}", headers=headers)
    assert status.status_code == 200
    assert status.json()["status"] == "ready"

    body = await _ask(client, headers, "How many days until refunds are issued?")
    assert body["abstained"] is False
    assert body["answer"] == llm.answer
    assert body["sources"]
    assert {s["filename"] for s in body["sources"]} == {"refunds.txt"}
    assert all(s["document_id"] == uploaded["id"] for s in body["sources"])
    assert all(s["score"] >= settings.RETRIEVAL_SIMILARITY_THRESHOLD for s in body["sources"])
    # The retrieved text reached the model's prompt.
    assert "Refunds are issued within 14 days" in llm.prompts[0]


async def test_off_topic_question_abstains_without_calling_the_model(
    client: httpx.AsyncClient, llm: RecordingChatModel
) -> None:
    headers = await _login(client, uuid.uuid4())
    await _upload(client, headers)

    body = await _ask(client, headers, "What is the weather like in Paris?")

    assert body == {"answer": ABSTAIN_MESSAGE, "abstained": True, "sources": []}
    assert llm.calls == []


async def test_other_tenant_cannot_see_the_document_or_its_content(
    client: httpx.AsyncClient, llm: RecordingChatModel
) -> None:
    owner = await _login(client, uuid.uuid4())
    other = await _login(client, uuid.uuid4())
    uploaded = await _upload(client, owner)

    status = await client.get(f"/api/v1/documents/{uploaded['id']}", headers=other)
    assert status.status_code == 404

    body = await _ask(client, other, "How many days until refunds are issued?")
    assert body["abstained"] is True
    assert body["sources"] == []
    assert llm.calls == []


async def test_uploaded_filename_cannot_escape_the_upload_folder(
    client: httpx.AsyncClient,
) -> None:
    tenant = uuid.uuid4()
    headers = await _login(client, tenant)

    uploaded = await _upload(client, headers, name="../../escape.txt")

    upload_dir = Path(settings.UPLOAD_DIR).resolve()
    stored = list(upload_dir.rglob("*escape.txt"))
    assert uploaded["filename"] == "escape.txt"
    assert len(stored) == 1
    assert stored[0].resolve().parent == upload_dir / str(tenant)
    assert not list(upload_dir.parent.glob("*escape.txt"))


async def test_document_list_is_scoped_to_the_tenant_and_newest_first(
    client: httpx.AsyncClient,
) -> None:
    owner = await _login(client, uuid.uuid4())
    other = await _login(client, uuid.uuid4())
    first = await _upload(client, owner, name="first.txt")
    second = await _upload(client, owner, name="second.txt")
    await _upload(client, other, name="not-mine.txt")

    response = await client.get("/api/v1/documents", headers=owner)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 2
    assert [d["id"] for d in body["items"]] == [second["id"], first["id"]]
    assert {d["filename"] for d in body["items"]} == {"first.txt", "second.txt"}
    assert all(d["status"] == "ready" and d["created_at"] for d in body["items"])


async def test_document_list_pages_and_filters_by_status(
    client: httpx.AsyncClient, sync_engine: Engine
) -> None:
    tenant = uuid.uuid4()
    headers = await _login(client, tenant)
    uploaded = [await _upload(client, headers, name=f"doc-{i}.txt") for i in range(3)]
    with sync_engine.begin() as conn:
        conn.execute(
            text("UPDATE documents SET status = 'failed' WHERE id = :id"),
            {"id": uploaded[0]["id"]},
        )

    page = (await client.get("/api/v1/documents?limit=2&offset=1", headers=headers)).json()
    failed = (await client.get("/api/v1/documents?status=failed", headers=headers)).json()

    assert page["total"] == 3
    assert (page["limit"], page["offset"]) == (2, 1)
    assert [d["filename"] for d in page["items"]] == ["doc-1.txt", "doc-0.txt"]
    assert failed["total"] == 1
    assert [d["id"] for d in failed["items"]] == [uploaded[0]["id"]]


async def test_viewer_can_list_but_bad_paging_is_rejected(client: httpx.AsyncClient) -> None:
    viewer = await _login(client, uuid.uuid4(), role="viewer")

    listed = await client.get("/api/v1/documents", headers=viewer)
    too_many = await client.get("/api/v1/documents?limit=101", headers=viewer)
    bad_status = await client.get("/api/v1/documents?status=deleted", headers=viewer)
    anonymous = await client.get("/api/v1/documents")

    assert listed.status_code == 200
    assert listed.json() == {"items": [], "total": 0, "limit": 50, "offset": 0}
    assert too_many.status_code == 422
    assert bad_status.status_code == 422
    assert anonymous.status_code == 401
