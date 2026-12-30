"""Auth token issuance tests."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings


def test_issue_token(client: TestClient) -> None:
    response = client.post("/api/v1/chat/token", json={"role": "agent"})
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["role"] == "agent"


def test_dev_token_route_is_hidden_when_turned_off(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "AUTH_DEV_TOKEN_ENABLED", False)

    response = client.post("/api/v1/chat/token", json={"role": "admin"})

    assert response.status_code == 404
    assert "access_token" not in response.text
