"""JWT, RBAC and upload-validation tests. None of these requests reach the database."""

from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from jose import jwt

from app.core.config import settings
from app.core.security import Role, create_access_token, decode_access_token


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _token(role: Role = Role.AGENT, **kwargs) -> str:
    return create_access_token(subject="user-1", tenant_id=uuid4(), role=role, **kwargs)


def test_create_and_decode_token() -> None:
    tenant_id = uuid4()
    token = create_access_token(
        subject="user-1",
        tenant_id=tenant_id,
        role=Role.ADMIN,
    )
    payload = decode_access_token(token)
    assert payload.sub == "user-1"
    assert payload.tenant_id == tenant_id
    assert payload.role == Role.ADMIN


def test_missing_token_is_rejected(client: TestClient) -> None:
    response = client.post("/api/v1/chat", json={"question": "hi"})
    assert response.status_code == 401


def test_expired_token_is_rejected(client: TestClient) -> None:
    token = _token(expires_delta=timedelta(seconds=-1))
    response = client.post("/api/v1/chat", headers=_bearer(token), json={"question": "hi"})
    assert response.status_code == 401


def test_tampered_token_is_rejected(client: TestClient) -> None:
    header, payload, signature = _token().split(".")
    tampered = f"{header}.{payload}.{signature[::-1]}"
    response = client.post("/api/v1/chat", headers=_bearer(tampered), json={"question": "hi"})
    assert response.status_code == 401


def test_token_signed_with_another_secret_is_rejected(client: TestClient) -> None:
    forged = jwt.encode(
        {"sub": "user-1", "tenant_id": str(uuid4()), "role": "admin"},
        "not-the-server-secret",
        algorithm=settings.JWT_ALGORITHM,
    )
    response = client.post("/api/v1/chat", headers=_bearer(forged), json={"question": "hi"})
    assert response.status_code == 401


def test_token_without_tenant_is_rejected(client: TestClient) -> None:
    token = jwt.encode(
        {"sub": "user-1", "role": "agent"},
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    response = client.post("/api/v1/chat", headers=_bearer(token), json={"question": "hi"})
    assert response.status_code == 401


def test_viewer_cannot_upload(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        headers=_bearer(_token(Role.VIEWER)),
        files={"file": ("faq.txt", b"Reset the password.", "text/plain")},
    )
    assert response.status_code == 403


@pytest.mark.parametrize("name", ["malware.exe", "notes", "page.html"])
def test_unsupported_file_type_is_rejected(client: TestClient, name: str) -> None:
    response = client.post(
        "/api/v1/documents",
        headers=_bearer(_token()),
        files={"file": (name, b"data", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_oversized_file_is_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
    response = client.post(
        "/api/v1/documents",
        headers=_bearer(_token()),
        files={"file": ("big.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
    )
    assert response.status_code == 400
    assert "max size" in response.json()["detail"]


def test_empty_question_is_rejected(client: TestClient) -> None:
    response = client.post("/api/v1/chat", headers=_bearer(_token()), json={"question": ""})
    assert response.status_code == 422
