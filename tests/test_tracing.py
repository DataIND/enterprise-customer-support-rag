"""LangSmith tracing: when it is on, and what chat and ingestion runs record."""

import logging
from typing import Any
from unittest.mock import Mock
from uuid import UUID, uuid4

import langsmith
import pytest
from langsmith import Client
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import tracing
from app.core.config import Settings, settings
from app.rag.search import RetrievedChunk
from app.services.rag import RAGService
from app.tasks.ingestion import ingest_document
from tests.fakes import HashEmbeddings, RecordingChatModel
from tests.test_ingestion import _document, _IngestSession

CHUNK_TEXT = "Refunds are issued within 14 days of purchase."


def _runs(client: Mock) -> dict[str, dict[str, Any]]:
    """Merge each run's create_run and update_run calls, keyed by run name."""
    runs: dict[str, dict[str, Any]] = {}
    for name, _args, kwargs in client.method_calls:
        if name not in ("create_run", "update_run"):
            continue
        run = runs.setdefault(kwargs["name"], {"metadata": {}, "tags": set()})
        extra = kwargs.get("extra") or {}
        run["metadata"].update(extra.get("metadata") or {})
        run["tags"].update(kwargs.get("tags") or [])
        if kwargs.get("inputs") is not None and name == "create_run":
            run["inputs"] = kwargs["inputs"]
        if kwargs.get("outputs") is not None:
            run["outputs"] = kwargs["outputs"]
    return runs


@pytest.fixture
def langsmith_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Turn tracing on with a recording client instead of the LangSmith API."""
    client = Mock(spec=Client)
    monkeypatch.setattr(tracing, "get_client", lambda: client)
    return client


@pytest.fixture
def search_returns(monkeypatch: pytest.MonkeyPatch):
    """Replace the pgvector search with fixed chunks."""

    def _set(chunks: list[RetrievedChunk]) -> None:
        class FakeSearch:
            def __init__(self, db) -> None:
                pass

            async def search(self, **_kwargs):
                return chunks

        monkeypatch.setattr("app.rag.retriever.Retriever", FakeSearch)

    return _set


def _chunk(tenant_id: UUID, score: float = 0.82) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        tenant_id=tenant_id,
        filename="refunds.txt",
        content=CHUNK_TEXT,
        score=score,
    )


def _service() -> RAGService:
    return RAGService(
        Mock(spec=AsyncSession), embeddings=HashEmbeddings(), chat_model=RecordingChatModel()
    )


def test_tracing_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.LANGSMITH_TRACING is False
    assert tracing.get_client() is None
    assert tracing.tracing_enabled() is False


def test_tracing_needs_an_api_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(settings, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(settings, "LANGSMITH_API_KEY", SecretStr(""))

    with caplog.at_level(logging.WARNING, logger="app.core.tracing"):
        assert tracing.get_client() is None
    assert "LANGSMITH_API_KEY is empty" in caplog.text


def test_client_uses_the_configured_key_and_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(settings, "LANGSMITH_API_KEY", SecretStr("lsv2-test-key"))
    monkeypatch.setattr(settings, "LANGSMITH_ENDPOINT", "https://langsmith.example.test")
    # A real Client contacts its server in the background; record the call instead.
    client_class = Mock(spec=Client)
    monkeypatch.setattr(tracing, "Client", client_class)

    client = tracing.get_client()

    client_class.assert_called_once_with(
        api_key="lsv2-test-key", api_url="https://langsmith.example.test"
    )
    assert client is client_class.return_value
    assert tracing.get_client() is client  # built once, then reused


def test_api_key_never_appears_in_settings_output() -> None:
    configured = Settings(_env_file=None, LANGSMITH_API_KEY="lsv2-secret-value")
    assert "lsv2-secret-value" not in repr(configured)
    assert "lsv2-secret-value" not in str(configured.model_dump())


async def test_chat_run_records_tenant_scores_and_answer(
    langsmith_client: Mock, search_returns
) -> None:
    tenant_id = uuid4()
    chunk = _chunk(tenant_id)
    search_returns([chunk])

    result = await _service().answer(tenant_id=tenant_id, question="How long do refunds take?")

    runs = _runs(langsmith_client)
    chat = runs["chat"]
    assert chat["inputs"] == {"question": "How long do refunds take?", "tenant_id": str(tenant_id)}
    assert chat["outputs"]["answer"] == result.answer
    assert chat["outputs"]["sources"] == [
        {"filename": "refunds.txt", "score": 0.82, "chunk_id": str(chunk.chunk_id)}
    ]
    assert chat["metadata"]["tenant_id"] == str(tenant_id)
    assert chat["metadata"]["abstained"] is False
    assert chat["metadata"]["retrieval_scores"] == [0.82]
    assert chat["metadata"]["top_score"] == 0.82
    assert {"chat", "answered"} <= chat["tags"]
    # The chain's own steps are traced under the chat run, with the tenant attached.
    assert "rag_answer" in runs
    assert runs["rag_answer"]["metadata"]["tenant_id"] == str(tenant_id)


async def test_abstained_chat_run_is_tagged(langsmith_client: Mock, search_returns) -> None:
    search_returns([])

    await _service().answer(tenant_id=uuid4(), question="What is the weather?")

    chat = _runs(langsmith_client)["chat"]
    assert chat["metadata"]["abstained"] is True
    assert chat["metadata"]["retrieval_scores"] == []
    assert chat["metadata"]["top_score"] is None
    assert "abstained" in chat["tags"]


async def test_nothing_is_sent_when_tracing_is_off_even_if_the_shell_says_on(
    monkeypatch: pytest.MonkeyPatch, search_returns
) -> None:
    # LangSmith's own switches say "on"; the application's settings say "off".
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-from-the-shell")
    sent: list[str] = []
    for method in ("create_run", "update_run", "batch_ingest_runs", "multipart_ingest"):
        monkeypatch.setattr(
            langsmith.Client, method, lambda *a, _m=method, **k: sent.append(_m), raising=False
        )
    search_returns([_chunk(uuid4())])

    await _service().answer(tenant_id=uuid4(), question="How long do refunds take?")

    assert sent == []


def test_ingestion_traces_counts_not_document_text(
    langsmith_client: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = _document()
    session = _IngestSession(document)
    monkeypatch.setattr("app.tasks.ingestion.SessionLocal", lambda: session)
    monkeypatch.setattr("app.tasks.ingestion._read_text", lambda _path: CHUNK_TEXT)
    monkeypatch.setattr("app.tasks.ingestion.get_embeddings", HashEmbeddings)

    ingest_document.push_request(retries=0)
    try:
        assert ingest_document.run(str(document.id))["status"] == "ready"
    finally:
        ingest_document.pop_request()

    run = _runs(langsmith_client)["embed_document_chunks"]
    assert run["inputs"] == {"chunk_count": 1}
    assert run["outputs"] == {"vector_count": 1, "dimensions": 768}
    assert run["metadata"]["document_id"] == str(document.id)
    assert run["metadata"]["tenant_id"] == str(document.tenant_id)
    assert run["metadata"]["chunk_count"] == 1
    assert "ingestion" in run["tags"]
    assert CHUNK_TEXT not in str(langsmith_client.method_calls)


def test_flush_sends_queued_runs_only_when_tracing_is_on(langsmith_client: Mock) -> None:
    tracing.flush()
    langsmith_client.flush.assert_called_once_with()


def test_flush_is_a_no_op_when_tracing_is_off() -> None:
    tracing.flush()  # no client: must not raise
