"""Schema, tenant-scoped search and ingestion against a real PostgreSQL + pgvector."""

import uuid
from pathlib import Path

from alembic import command
from sqlalchemy import Engine, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk, DocumentStatus, Tenant
from app.services.rag import Retriever, tenant_scoped_search_statement
from tests.integration.conftest import HashEmbeddings, alembic_config

INDEX_NAME = "ix_document_chunks_embedding_cosine_hnsw"


def _add_document(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    texts: list[str],
    embeddings: HashEmbeddings,
    filename: str = "faq.txt",
) -> Document:
    if session.get(Tenant, tenant_id) is None:
        session.add(Tenant(id=tenant_id, name=f"tenant-{tenant_id}"))
    document = Document(
        tenant_id=tenant_id,
        filename=filename,
        storage_path=f"/nowhere/{filename}",
        status=DocumentStatus.READY,
    )
    session.add(document)
    session.flush()
    for index, content in enumerate(texts):
        session.add(
            DocumentChunk(
                tenant_id=tenant_id,
                document_id=document.id,
                chunk_index=index,
                content=content,
                embedding=embeddings.vector(content),
            )
        )
    session.commit()
    return document


def test_migrations_create_768_dim_column_and_cosine_hnsw_index(sync_engine: Engine) -> None:
    with sync_engine.connect() as conn:
        column_type = conn.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
            )
        )
        index_def = conn.scalar(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = :name"),
            {"name": INDEX_NAME},
        )
    assert column_type == "vector(768)"
    assert index_def is not None
    assert "hnsw" in index_def
    assert "vector_cosine_ops" in index_def


def test_migrations_downgrade_to_base_and_upgrade_again(
    database_url: str, sync_engine: Engine
) -> None:
    config = alembic_config(database_url)
    command.downgrade(config, "base")
    with sync_engine.connect() as conn:
        assert conn.scalar(text("SELECT to_regclass('document_chunks')")) is None
    command.upgrade(config, "head")
    with sync_engine.connect() as conn:
        assert conn.scalar(text("SELECT to_regclass('document_chunks')")) is not None


async def test_search_never_returns_another_tenants_chunks(
    sync_engine: Engine,
    session_factory: async_sessionmaker[AsyncSession],
    embeddings: HashEmbeddings,
) -> None:
    tenant_a, tenant_b, tenant_c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    text_ = "Refunds are issued within 14 days of purchase."
    with Session(sync_engine) as session:
        _add_document(session, tenant_id=tenant_a, texts=[text_], embeddings=embeddings)
        doc_b = _add_document(session, tenant_id=tenant_b, texts=[text_], embeddings=embeddings)
        doc_b_id = doc_b.id

    query = embeddings.vector("How long do refunds take?")
    async with session_factory() as db:
        hits_b = await Retriever(db).search(
            tenant_id=tenant_b, query_embedding=query, threshold=0.0
        )
        hits_c = await Retriever(db).search(
            tenant_id=tenant_c, query_embedding=query, threshold=0.0
        )

    assert [hit.document_id for hit in hits_b] == [doc_b_id]
    assert hits_c == []


async def test_search_applies_threshold_and_orders_by_similarity(
    sync_engine: Engine,
    session_factory: async_sessionmaker[AsyncSession],
    embeddings: HashEmbeddings,
) -> None:
    tenant = uuid.uuid4()
    with Session(sync_engine) as session:
        _add_document(
            session,
            tenant_id=tenant,
            texts=[
                "Shipping takes five business days.",
                "Refunds are issued within 14 days of purchase.",
                "Refunds need the order number.",
            ],
            embeddings=embeddings,
        )

    query = embeddings.vector("refunds order number")
    async with session_factory() as db:
        everything = await Retriever(db).search(
            tenant_id=tenant, query_embedding=query, threshold=0.0
        )
        relevant = await Retriever(db).search(
            tenant_id=tenant, query_embedding=query, threshold=0.3
        )

    scores = [hit.score for hit in everything]
    assert scores == sorted(scores, reverse=True)
    assert everything[0].content == "Refunds need the order number."
    assert all(hit.score >= 0.3 for hit in relevant)
    assert "Shipping takes five business days." not in [hit.content for hit in relevant]


def test_tenant_search_query_can_be_served_by_the_hnsw_index(
    sync_engine: Engine, embeddings: HashEmbeddings
) -> None:
    """Guard the query shape: ORDER BY cosine distance + LIMIT must stay index-friendly.

    For a small tenant the planner rightly prefers the tenant_id index and a sort,
    so this test takes that option away (and sequential scans) inside a transaction
    that is rolled back. If the HNSW index still serves the plan, a change such as
    ordering by ``1 - distance`` would be caught here.
    """
    tenant = uuid.uuid4()
    with Session(sync_engine) as session:
        _add_document(
            session,
            tenant_id=tenant,
            texts=[f"Answer number {i} about billing." for i in range(20)],
            embeddings=embeddings,
        )
    statement = tenant_scoped_search_statement(
        tenant_id=tenant, query_embedding=embeddings.vector("billing"), top_k=5
    )
    compiled = statement.compile(sync_engine, compile_kwargs={"literal_binds": True})

    with sync_engine.connect() as conn:
        transaction = conn.begin()
        try:
            conn.execute(text("DROP INDEX ix_document_chunks_tenant_id"))
            conn.execute(text("SET LOCAL enable_seqscan = off"))
            plan = "\n".join(conn.execute(text(f"EXPLAIN {compiled}")).scalars())
        finally:
            transaction.rollback()

    assert INDEX_NAME in plan
    with sync_engine.connect() as conn:
        assert conn.scalar(text("SELECT to_regclass('ix_document_chunks_tenant_id')")) is not None


def _upload_file(session: Session, tmp_path: Path, tenant: uuid.UUID, body: str) -> str:
    path = tmp_path / f"{uuid.uuid4()}.txt"
    path.write_text(body)
    session.add(Tenant(id=tenant, name="tenant"))
    document = Document(
        tenant_id=tenant,
        filename=path.name,
        storage_path=str(path),
        status=DocumentStatus.PENDING,
    )
    session.add(document)
    session.commit()
    return str(document.id)


def test_reingesting_a_document_replaces_its_chunks(
    sync_engine: Engine, tmp_path: Path, run_ingestion
) -> None:
    tenant = uuid.uuid4()
    with Session(sync_engine) as session:
        document_id = _upload_file(
            session, tmp_path, tenant, "Refunds are issued within 14 days of purchase."
        )

    def chunks() -> list[DocumentChunk]:
        with Session(sync_engine) as session:
            return list(
                session.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_id == uuid.UUID(document_id))
                )
            )

    assert run_ingestion(document_id)["status"] == "ready"
    first = chunks()
    assert run_ingestion(document_id)["status"] == "ready"
    second = chunks()

    assert len(first) == len(second) > 0
    assert {c.id for c in first}.isdisjoint({c.id for c in second})
    assert all(c.tenant_id == tenant for c in second)
    with Session(sync_engine) as session:
        document = session.get(Document, uuid.UUID(document_id))
        assert document is not None
        assert document.status == DocumentStatus.READY


def test_document_without_text_is_marked_failed(
    sync_engine: Engine, tmp_path: Path, run_ingestion
) -> None:
    with Session(sync_engine) as session:
        document_id = _upload_file(session, tmp_path, uuid.uuid4(), "   \n  ")

    assert run_ingestion(document_id)["status"] == "failed"
    with Session(sync_engine) as session:
        document = session.get(Document, uuid.UUID(document_id))
        assert document is not None
        assert document.status == DocumentStatus.FAILED
        assert document.error_message == "No extractable text"
        count = session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
        )
        assert count == 0
