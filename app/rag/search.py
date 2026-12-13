"""Tenant-scoped cosine search over document chunks in PostgreSQL + pgvector.

The LangChain retriever in ``app.rag.retriever`` calls ``Retriever.search``; chunks
live in the application's own tables, not LangChain's default PGVector tables.
"""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Select, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import Document, DocumentChunk


def pgvector_supports_iterative_scan(version: str) -> bool:
    """Return whether this pgvector release can filter an HNSW scan by tenant."""
    parsed: list[int] = []
    for part in version.split(".")[:2]:
        digits = "".join(character for character in part if character.isdigit())
        parsed.append(int(digits or "0"))
    while len(parsed) < 2:
        parsed.append(0)
    return (parsed[0], parsed[1]) >= (0, 8)


async def enable_filtered_hnsw_scan(db: AsyncSession) -> None:
    """Keep the cosine HNSW scan going until the tenant filter fills the limit."""
    version = await db.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
    if not isinstance(version, str) or not pgvector_supports_iterative_scan(version):
        return
    await db.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))


def tenant_scoped_search_statement(
    *,
    tenant_id: UUID,
    query_embedding: list[float],
    top_k: int,
) -> Select:
    """Build a tenant-scoped cosine search. The tenant predicate is required."""
    distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    return (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.tenant_id,
            DocumentChunk.content,
            Document.filename,
            (1 - distance).label("score"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.tenant_id == tenant_id)
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance)
        .limit(top_k)
    )


@dataclass
class RetrievedChunk:
    """A retrieved chunk with similarity score."""

    chunk_id: UUID
    document_id: UUID
    tenant_id: UUID
    filename: str
    content: str
    score: float


class Retriever:
    """Retrieve relevant chunks for a tenant using pgvector."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def search(
        self,
        *,
        tenant_id: UUID,
        query_embedding: list[float],
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks for the tenant above the similarity threshold."""
        k = top_k or settings.RETRIEVAL_TOP_K
        min_score = threshold if threshold is not None else settings.RETRIEVAL_SIMILARITY_THRESHOLD

        await enable_filtered_hnsw_scan(self.db)
        stmt = tenant_scoped_search_statement(
            tenant_id=tenant_id,
            query_embedding=query_embedding,
            top_k=k,
        )
        rows = (await self.db.execute(stmt)).all()
        results: list[RetrievedChunk] = []
        for row in rows:
            if row.score is None or float(row.score) < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=row.id,
                    document_id=row.document_id,
                    tenant_id=row.tenant_id,
                    filename=row.filename,
                    content=row.content,
                    score=float(row.score),
                )
            )
        return results
