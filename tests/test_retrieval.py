"""Tenant-scoped cosine search stays filtered when the HNSW index is used."""

from uuid import uuid4

from sqlalchemy.dialects import postgresql

from app.services.rag import (
    Retriever,
    enable_filtered_hnsw_scan,
    pgvector_supports_iterative_scan,
    tenant_scoped_search_statement,
)


class _Rows:
    def all(self):
        return []


class _DB:
    def __init__(self, version: str | None) -> None:
        self.version = version
        self.calls = []

    async def scalar(self, statement):
        self.calls.append(statement)
        return self.version

    async def execute(self, statement):
        self.calls.append(statement)
        return _Rows()


def test_pgvector_iterative_scan_requires_0_8() -> None:
    assert pgvector_supports_iterative_scan("0.8.0")
    assert pgvector_supports_iterative_scan("0.8")
    assert not pgvector_supports_iterative_scan("0.7.4")


def test_search_statement_filters_tenant_and_orders_by_cosine() -> None:
    tenant_id = uuid4()
    statement = tenant_scoped_search_statement(
        tenant_id=tenant_id,
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
    )
    sql = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )
    assert "document_chunks.tenant_id" in sql
    assert str(tenant_id) in sql
    assert "<=>" in sql
    assert "embedding IS NOT NULL" in sql


async def test_search_enables_iterative_scan_on_pgvector_0_8() -> None:
    db = _DB("0.8.0")
    await Retriever(db).search(
        tenant_id=uuid4(), query_embedding=[0.1, 0.2], top_k=3, threshold=0.0
    )
    rendered = [str(call) for call in db.calls]
    assert any("hnsw.iterative_scan" in statement for statement in rendered)
    assert any("document_chunks.tenant_id" in statement for statement in rendered)


async def test_search_skips_iterative_scan_on_older_pgvector() -> None:
    db = _DB("0.7.0")
    await enable_filtered_hnsw_scan(db)
    rendered = [str(call) for call in db.calls]
    assert rendered
    assert all("hnsw.iterative_scan" not in statement for statement in rendered)
