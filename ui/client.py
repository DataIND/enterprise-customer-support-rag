"""Typed HTTP client for the support RAG API.

The Streamlit app and ``scripts/seed_demo.py`` both use it. It talks to the API over
HTTP only and never imports ``app``, so the UI image stays small and the UI goes
through the same authentication, RBAC and tenant checks as any other client.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

import httpx

# Generous: the first answer after startup waits for Ollama to load the model.
DEFAULT_TIMEOUT_SECONDS = 120.0


class ApiError(Exception):
    """The API could not be reached or answered with an error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class Session:
    """A signed-in user: the JWT plus the claims the UI shows."""

    access_token: str
    tenant_id: str
    role: str


@dataclass(frozen=True)
class Source:
    """One retrieved chunk cited by an answer."""

    document_id: str
    chunk_id: str
    filename: str
    score: float
    excerpt: str

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Self:
        return cls(
            document_id=data["document_id"],
            chunk_id=data["chunk_id"],
            filename=data["filename"],
            score=float(data["score"]),
            excerpt=data["excerpt"],
        )


@dataclass(frozen=True)
class Answer:
    """The API's answer, with the round-trip time measured by the client."""

    answer: str
    abstained: bool
    sources: list[Source]
    latency_ms: float

    @classmethod
    def from_json(cls, data: dict[str, Any], latency_ms: float) -> Self:
        return cls(
            answer=data["answer"],
            abstained=bool(data["abstained"]),
            sources=[Source.from_json(s) for s in data["sources"]],
            latency_ms=latency_ms,
        )


@dataclass(frozen=True)
class DocumentInfo:
    """Document metadata and ingestion status."""

    id: str
    filename: str
    status: str
    tenant_id: str
    error_message: str | None
    created_at: datetime | None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Self:
        created = data.get("created_at")
        return cls(
            id=data["id"],
            filename=data["filename"],
            status=data["status"],
            tenant_id=data["tenant_id"],
            error_message=data.get("error_message"),
            created_at=datetime.fromisoformat(created) if created else None,
        )

    @property
    def in_progress(self) -> bool:
        return self.status in {"pending", "processing"}


@dataclass(frozen=True)
class DocumentPage:
    """One page of ``GET /api/v1/documents``."""

    items: list[DocumentInfo]
    total: int


class RagApiClient:
    """Small synchronous client; Streamlit scripts run synchronously."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=timeout, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def health(self) -> bool:
        """True when ``GET /health`` answers ok."""
        try:
            return self._request("GET", "/health").get("status") == "ok"
        except ApiError:
            return False

    def login(self, tenant_id: str, role: str, user_id: str) -> Session:
        """Get a development token for a tenant and role."""
        data = self._request(
            "POST",
            "/api/v1/chat/token",
            json={"tenant_id": tenant_id, "role": role, "user_id": user_id},
        )
        return Session(
            access_token=data["access_token"], tenant_id=data["tenant_id"], role=data["role"]
        )

    def ask(self, question: str) -> Answer:
        """Ask a question; the answer is grounded in the caller's tenant documents."""
        started = time.perf_counter()
        data = self._request("POST", "/api/v1/chat", json={"question": question})
        return Answer.from_json(data, latency_ms=(time.perf_counter() - started) * 1000)

    def upload(
        self, filename: str, content: bytes, content_type: str | None = None
    ) -> DocumentInfo:
        """Upload a document; ingestion continues in the background."""
        files = {"file": (filename, content, content_type or "application/octet-stream")}
        return DocumentInfo.from_json(self._request("POST", "/api/v1/documents", files=files))

    def list_documents(self, *, limit: int = 100, offset: int = 0) -> DocumentPage:
        """List the caller's tenant documents, newest first."""
        data = self._request("GET", "/api/v1/documents", params={"limit": limit, "offset": offset})
        return DocumentPage(
            items=[DocumentInfo.from_json(d) for d in data["items"]], total=data["total"]
        )

    def get_document(self, document_id: str) -> DocumentInfo:
        return DocumentInfo.from_json(self._request("GET", f"/api/v1/documents/{document_id}"))

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError(f"The API at {self.base_url} did not answer in time.") from exc
        except httpx.TransportError as exc:
            raise ApiError(f"Cannot reach the API at {self.base_url}. Is it running?") from exc

        if response.is_success:
            body: dict[str, Any] = response.json()
            return body
        raise ApiError(_error_message(response), status_code=response.status_code)


def _error_message(response: httpx.Response) -> str:
    """Turn an error response into one readable line."""
    if response.status_code == 401:
        return "Your session has expired or is invalid. Sign in again."
    if response.status_code == 403:
        return "Your role is not allowed to do this."
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(str(item.get("msg", item)) for item in detail)
    return f"API error {response.status_code}: {detail or response.reason_phrase}"
