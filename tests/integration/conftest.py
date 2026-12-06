"""Fixtures for tests that run against a real PostgreSQL + pgvector database.

Set ``TEST_DATABASE_URL`` to run them, for example with the Compose database:

    TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag_test

The database is created if it is missing, and its ``public`` schema is dropped
and rebuilt from the Alembic migrations, so the URL must name a database whose
name contains "test". Without the variable, these tests are skipped.

Ollama is replaced by deterministic fakes, so no model server is needed.
"""

import hashlib
import math
import os
import re
from collections.abc import AsyncGenerator, Generator, Iterator
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.db.session import get_db
from app.main import app
from app.rag.providers import EmbeddingProvider, LLMProvider
from app.tasks.ingestion import ingest_document

ROOT = Path(__file__).resolve().parents[2]
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in", "is", "it",
    "my", "of", "on", "or", "the", "to", "what", "when", "with", "you", "your",
}  # fmt: skip


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    here = Path(__file__).parent
    for item in items:
        if here in Path(str(item.fspath)).parents:
            item.add_marker(pytest.mark.integration)


class HashEmbeddings(EmbeddingProvider):
    """Bag-of-words vectors: texts that share words get a high cosine score."""

    def __init__(self, dimensions: int | None = None) -> None:
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS

    def vector(self, text_: str) -> list[float]:
        values = [0.0] * self.dimensions
        values[0] = 0.01  # never an all-zero vector, whose cosine distance is undefined
        for word in _WORD.findall(text_.lower()):
            if word in _STOPWORDS:
                continue
            index = 1 + int(hashlib.md5(word.encode()).hexdigest(), 16) % (self.dimensions - 1)
            values[index] += 1.0
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(t) for t in texts]


class RecordingLLM(LLMProvider):
    """Returns a fixed answer and records every prompt it was sent."""

    ANSWER = "Refunds are issued within 14 days."

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def complete(self, *, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.ANSWER


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    name = make_url(url).database or ""
    if "test" not in name:
        pytest.fail(f"Refusing to reset database {name!r}: its name must contain 'test'.")

    _create_database_if_missing(url)
    engine = create_engine(url, poolclass=NullPool)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    engine.dispose()
    command.upgrade(alembic_config(url), "head")
    return url


def alembic_config(url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _create_database_if_missing(url: str) -> None:
    target = make_url(url)
    admin = create_engine(
        target.set(database="postgres"), isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    with admin.connect() as conn:
        exists = conn.scalar(
            text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": target.database}
        )
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{target.database}"'))
    admin.dispose()


@pytest.fixture(scope="session")
def sync_engine(database_url: str) -> Iterator[Engine]:
    engine = create_engine(database_url, poolclass=NullPool)
    yield engine
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_tables(sync_engine: Engine) -> None:
    """Start every test with empty tables."""
    with sync_engine.begin() as conn:
        conn.execute(text("TRUNCATE tenants, documents, document_chunks CASCADE"))


@pytest.fixture
async def session_factory(database_url: str) -> AsyncGenerator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(database_url, poolclass=NullPool)
    yield async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await engine.dispose()


@pytest.fixture
def embeddings() -> HashEmbeddings:
    return HashEmbeddings()


@pytest.fixture
def llm() -> RecordingLLM:
    return RecordingLLM()


@pytest.fixture
def wired(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sync_engine: Engine,
    embeddings: HashEmbeddings,
    llm: RecordingLLM,
) -> None:
    """Point the worker at the test database and swap Ollama for the fakes."""
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "RETRIEVAL_SIMILARITY_THRESHOLD", 0.3)
    monkeypatch.setattr("app.tasks.ingestion.SessionLocal", sessionmaker(bind=sync_engine))
    monkeypatch.setattr("app.tasks.ingestion.get_embedding_provider", lambda: embeddings)
    monkeypatch.setattr("app.services.rag.get_embedding_provider", lambda: embeddings)
    monkeypatch.setattr("app.services.rag.get_llm_provider", lambda: llm)
    # Run ingestion inline instead of sending it to a Celery worker.
    monkeypatch.setattr(
        "app.services.documents.ingest_document.delay",
        lambda document_id: ingest_document.apply(args=[document_id]),
    )


@pytest.fixture
async def client(
    wired: None, session_factory: async_sessionmaker[AsyncSession]
) -> AsyncGenerator[httpx.AsyncClient]:
    async def _get_db() -> AsyncGenerator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http
    app.dependency_overrides.clear()


@pytest.fixture
def run_ingestion(wired: None) -> Generator:
    """Run the Celery ingestion task in-process and return its result."""

    def _run(document_id: str) -> dict:
        return ingest_document.apply(args=[document_id]).get()

    yield _run
