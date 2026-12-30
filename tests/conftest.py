"""Shared pytest fixtures."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core import tracing
from app.core.config import settings
from app.main import app


@pytest.fixture(autouse=True)
def tracing_off(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Never send test runs to LangSmith, whatever LANGSMITH_* the shell has set."""
    monkeypatch.setattr(settings, "LANGSMITH_TRACING", False)
    tracing.reset_client()
    yield
    tracing.reset_client()


@pytest.fixture
def client() -> TestClient:
    """HTTP test client for the FastAPI app."""
    return TestClient(app)
