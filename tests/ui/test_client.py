"""The UI's HTTP client: request shapes, parsing, and readable errors."""

import json

import httpx
import pytest

from ui.client import ApiError, RagApiClient

TENANT = "11111111-1111-4111-8111-111111111111"
DOC = {
    "id": "d0c5d0c5-0000-4000-8000-000000000001",
    "filename": "refunds.md",
    "status": "processing",
    "tenant_id": TENANT,
    "error_message": None,
    "created_at": "2026-12-16T09:30:00+00:00",
    "updated_at": "2026-12-16T09:30:00+00:00",
}


def _client(handler, token: str | None = "tok") -> RagApiClient:
    return RagApiClient("http://api.test/", token, transport=httpx.MockTransport(handler))


def test_login_posts_the_tenant_and_role_and_returns_a_session() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": "jwt",
                "token_type": "bearer",
                "tenant_id": TENANT,
                "role": "viewer",
            },
        )

    session = _client(handler, token=None).login(TENANT, "viewer", "dana")

    assert (session.access_token, session.tenant_id, session.role) == ("jwt", TENANT, "viewer")
    assert seen[0].url.path == "/api/v1/chat/token"
    assert json.loads(seen[0].content) == {"tenant_id": TENANT, "role": "viewer", "user_id": "dana"}
    assert "authorization" not in seen[0].headers


def test_ask_sends_the_bearer_token_and_parses_sources() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer tok"
        assert json.loads(request.content) == {"question": "Refunds?"}
        return httpx.Response(
            200,
            json={
                "answer": "Within 14 days.",
                "abstained": False,
                "sources": [
                    {
                        "document_id": DOC["id"],
                        "chunk_id": "c1",
                        "filename": "refunds.md",
                        "score": 0.81,
                        "excerpt": "Refunds are issued within 14 days.",
                    }
                ],
            },
        )

    answer = _client(handler).ask("Refunds?")

    assert answer.answer == "Within 14 days."
    assert answer.abstained is False
    assert answer.sources[0].filename == "refunds.md"
    assert answer.sources[0].score == pytest.approx(0.81)
    assert answer.latency_ms >= 0


def test_upload_sends_multipart_and_list_parses_documents() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert b'filename="refunds.md"' in request.content
            assert b"Refund policy" in request.content
            return httpx.Response(202, json={**DOC, "status": "pending"})
        assert request.url.params["limit"] == "100"
        return httpx.Response(200, json={"items": [DOC], "total": 1, "limit": 100, "offset": 0})

    client = _client(handler)
    uploaded = client.upload("refunds.md", b"Refund policy", "text/markdown")
    page = client.list_documents()

    assert uploaded.status == "pending"
    assert uploaded.in_progress
    assert page.total == 1
    assert page.items[0].created_at is not None
    assert page.items[0].created_at.year == 2026


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, {"detail": "Could not validate credentials"}, "Sign in again"),
        (403, {"detail": "Insufficient permissions"}, "role is not allowed"),
        (400, {"detail": "Unsupported file type: .exe"}, "Unsupported file type: .exe"),
        (
            422,
            {"detail": [{"msg": "String should have at least 1 character"}]},
            "at least 1 character",
        ),
    ],
)
def test_error_responses_become_readable_messages(status: int, body: dict, expected: str) -> None:
    client = _client(lambda request: httpx.Response(status, json=body))

    with pytest.raises(ApiError) as caught:
        client.ask("x")

    assert caught.value.status_code == status
    assert expected in caught.value.message


def test_unreachable_api_is_reported_and_health_is_false() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = _client(handler)

    assert client.health() is False
    with pytest.raises(ApiError, match=r"Cannot reach the API at http://api\.test"):
        client.list_documents()
