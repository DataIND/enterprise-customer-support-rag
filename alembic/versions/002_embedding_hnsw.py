"""Cosine HNSW index for tenant-scoped chunk search.

Revision ID: 002_embedding_hnsw
Revises: 001_initial
Create Date: 2026-12-02

nomic-embed-text stores 768-dimension vectors. A database created with
vector(1536) cannot cast those values to vector(768). This revision clears
incompatible embeddings, resizes the column, and marks the affected documents
failed so they can be re-ingested.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "002_embedding_hnsw"
down_revision: Union[str, None] = "001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIMENSIONS = 768
INDEX_NAME = "ix_document_chunks_embedding_cosine_hnsw"
REEMBED_MESSAGE = (
    "Embedding column resized to 768 for nomic-embed-text. "
    "Previous vectors were discarded; re-ingest this document before search."
)


def _embedding_typmod(connection) -> int | None:
    row = connection.execute(
        sa.text(
            """
            SELECT a.atttypmod
            FROM pg_attribute AS a
            JOIN pg_class AS c ON c.oid = a.attrelid
            JOIN pg_namespace AS n ON n.oid = c.relnamespace
            WHERE n.nspname = current_schema()
              AND c.relname = 'document_chunks'
              AND a.attname = 'embedding'
              AND NOT a.attisdropped
            """
        )
    ).one_or_none()
    if row is None:
        return None
    return int(row[0])


def upgrade() -> None:
    connection = op.get_bind()
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    dimensions = _embedding_typmod(connection)
    if dimensions is None:
        raise RuntimeError("document_chunks.embedding is missing; apply 001_initial first")
    if dimensions != EMBEDDING_DIMENSIONS:
        if dimensions > 0:
            op.execute(
                sa.text(
                    """
                    UPDATE documents
                    SET status = 'failed',
                        error_message = :message,
                        updated_at = now()
                    WHERE id IN (
                        SELECT DISTINCT document_id
                        FROM document_chunks
                        WHERE embedding IS NOT NULL
                    )
                    """
                ).bindparams(message=REEMBED_MESSAGE)
            )
            op.execute(
                f"""
                ALTER TABLE document_chunks
                ALTER COLUMN embedding TYPE vector({EMBEDDING_DIMENSIONS})
                USING NULL::vector({EMBEDDING_DIMENSIONS})
                """
            )
        else:
            op.execute(
                f"""
                ALTER TABLE document_chunks
                ALTER COLUMN embedding TYPE vector({EMBEDDING_DIMENSIONS})
                USING embedding::vector({EMBEDDING_DIMENSIONS})
                """
            )
    op.execute(sa.text(f"DROP INDEX IF EXISTS {INDEX_NAME}"))
    op.create_index(
        INDEX_NAME,
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index(INDEX_NAME, table_name="document_chunks")
