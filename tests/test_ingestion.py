"""Ingestion enqueue, retry, and idempotent chunk replacement."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.sql.dml import Delete

from app.db.models import DocumentChunk, DocumentStatus, Tenant
from app.services.documents import DocumentService
from app.tasks.ingestion import ingest_document


class _Upload:
    def __init__(self, name: str, data: bytes) -> None:
        self.filename = name
        self.content_type = "text/plain"
        self._data = data

    async def read(self) -> bytes:
        return self._data


class _Session:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.statements: list[object] = []
        self.commits = 0

    def get(self, model, key):
        if model is Tenant:
            return next((row for row in self.added if isinstance(row, Tenant)), None)
        return None

    def add(self, obj) -> None:
        self.added.append(obj)

    def flush(self) -> None:
        return None

    def commit(self) -> None:
        self.commits += 1

    def refresh(self, obj) -> None:
        return None

    def execute(self, statement):
        self.statements.append(statement)
        return None


def test_enqueue_failure_marks_document_failed(tmp_path, monkeypatch) -> None:
    def fail_enqueue(*_args, **_kwargs):
        raise ConnectionError("broker down")

    monkeypatch.setattr("app.services.documents.ingest_document.delay", fail_enqueue)
    session = _Session()
    service = DocumentService(session, upload_dir=str(tmp_path))
    document = asyncio.run(
        service.upload(
            tenant_id=uuid4(),
            uploaded_by="agent-1",
            file=_Upload("faq.txt", b"Reset the password."),
        )
    )

    assert document.status == DocumentStatus.FAILED
    assert document.error_message is not None
    assert "broker down" in document.error_message
    assert session.commits >= 2
    assert (tmp_path / str(document.tenant_id)).exists()


class _IngestSession:
    def __init__(self, document) -> None:
        self.document = document
        self.added: list[object] = []
        self.statements: list[object] = []
        self.events: list[str] = []
        self.closed = False

    def get(self, _model, _key):
        return self.document

    def add(self, obj) -> None:
        self.added.append(obj)
        self.events.append("add")

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def execute(self, statement):
        self.statements.append(statement)
        self.events.append("execute")
        return None

    def close(self) -> None:
        self.closed = True


def _document() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        tenant_id=uuid4(),
        storage_path="/tmp/faq.txt",
        status=DocumentStatus.PENDING,
        error_message="stale",
    )


def test_retry_leaves_document_processing(monkeypatch) -> None:
    document = _document()
    session = _IngestSession(document)

    async def explode(_chunks):
        raise RuntimeError("embed unavailable")

    monkeypatch.setattr("app.tasks.ingestion.SessionLocal", lambda: session)
    monkeypatch.setattr("app.tasks.ingestion._read_text", lambda _path: "Reset the password.")
    monkeypatch.setattr("app.tasks.ingestion._embed_chunks", explode)

    # A direct call re-raises the original error. The worker turns self.retry into a retry.
    ingest_document.push_request(retries=0)
    try:
        with pytest.raises(RuntimeError, match="embed unavailable"):
            ingest_document.run(str(document.id))
    finally:
        ingest_document.pop_request()

    assert document.status == DocumentStatus.PROCESSING
    assert document.error_message is None
    assert session.closed


def test_last_retry_marks_document_failed(monkeypatch) -> None:
    document = _document()
    session = _IngestSession(document)

    async def explode(_chunks):
        raise RuntimeError("embed unavailable")

    monkeypatch.setattr("app.tasks.ingestion.SessionLocal", lambda: session)
    monkeypatch.setattr("app.tasks.ingestion._read_text", lambda _path: "Reset the password.")
    monkeypatch.setattr("app.tasks.ingestion._embed_chunks", explode)

    ingest_document.push_request(retries=ingest_document.max_retries)
    try:
        with pytest.raises(RuntimeError, match="embed unavailable"):
            ingest_document.run(str(document.id))
    finally:
        ingest_document.pop_request()

    assert document.status == DocumentStatus.FAILED
    assert document.error_message == "embed unavailable"


def test_reingest_deletes_chunks_before_insert(monkeypatch) -> None:
    document = _document()
    session = _IngestSession(document)

    async def embed(chunks):
        return [[0.1, 0.2] for _ in chunks]

    monkeypatch.setattr("app.tasks.ingestion.SessionLocal", lambda: session)
    monkeypatch.setattr(
        "app.tasks.ingestion._read_text",
        lambda _path: "Reset the password from the console.",
    )
    monkeypatch.setattr("app.tasks.ingestion._embed_chunks", embed)

    ingest_document.push_request(retries=0)
    try:
        result = ingest_document.run(str(document.id))
    finally:
        ingest_document.pop_request()

    deletes = [statement for statement in session.statements if isinstance(statement, Delete)]
    chunks = [row for row in session.added if isinstance(row, DocumentChunk)]
    assert result["status"] == "ready"
    assert document.status == DocumentStatus.READY
    assert deletes
    assert chunks
    assert all(chunk.document_id == document.id for chunk in chunks)
    assert all(chunk.token_count and chunk.token_count > 0 for chunk in chunks)
    assert session.events.index("execute") < session.events.index("add")
