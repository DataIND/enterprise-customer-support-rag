"""End-to-end API flow: token, upload, ingestion, and tenant-scoped answers."""

import uuid
from pathlib import Path

import httpx

from app.core.config import settings
from app.services.rag import ABSTAIN_MESSAGE
from tests.integration.conftest import RecordingLLM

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
    client: httpx.AsyncClient, llm: RecordingLLM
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
    assert body["answer"] == RecordingLLM.ANSWER
    assert body["sources"]
    assert {s["filename"] for s in body["sources"]} == {"refunds.txt"}
    assert all(s["document_id"] == uploaded["id"] for s in body["sources"])
    assert all(s["score"] >= settings.RETRIEVAL_SIMILARITY_THRESHOLD for s in body["sources"])
    # The retrieved text reached the model's prompt.
    assert "Refunds are issued within 14 days" in llm.prompts[0]


async def test_off_topic_question_abstains_without_calling_the_model(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    headers = await _login(client, uuid.uuid4())
    await _upload(client, headers)

    body = await _ask(client, headers, "What is the weather like in Paris?")

    assert body == {"answer": ABSTAIN_MESSAGE, "abstained": True, "sources": []}
    assert llm.prompts == []


async def test_other_tenant_cannot_see_the_document_or_its_content(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    owner = await _login(client, uuid.uuid4())
    other = await _login(client, uuid.uuid4())
    uploaded = await _upload(client, owner)

    status = await client.get(f"/api/v1/documents/{uploaded['id']}", headers=other)
    assert status.status_code == 404

    body = await _ask(client, other, "How many days until refunds are issued?")
    assert body["abstained"] is True
    assert body["sources"] == []
    assert llm.prompts == []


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
