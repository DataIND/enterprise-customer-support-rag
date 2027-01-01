"""Build the evaluation corpus: a fresh database holding the demo documents.

Every run rebuilds the schema from the Alembic migrations and indexes
``knowledge/demo/`` through ``app.tasks.ingestion.index_document``, the same code the
Celery worker runs, so the scores describe what production would retrieve with the
configured embedding model and chunk size.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app.db.models import Document, DocumentStatus, Tenant
from app.tasks.ingestion import index_document
from ui.demo import DEMO_DOCS_DIR, DEMO_TENANTS

ROOT = Path(__file__).resolve().parents[1]


def check_eval_database(url: str) -> None:
    """Refuse to reset any database whose name does not contain 'eval'."""
    name = make_url(url).database or ""
    if "eval" not in name:
        raise ValueError(
            f"Refusing to reset database {name!r}: the evaluation database name must contain "
            "'eval' (for example rag_eval). Set EVAL_DATABASE_URL."
        )


def reset_database(url: str) -> None:
    """Create the database if needed, drop its schema and run all migrations."""
    check_eval_database(url)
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

    engine = create_engine(url, poolclass=NullPool)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    engine.dispose()

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(config, "head")


def load_demo_corpus(session: Session, docs_dir: Path = DEMO_DOCS_DIR) -> dict[str, int]:
    """Index every demo document for its tenant. Returns chunks per tenant folder."""
    chunks: dict[str, int] = {}
    for tenant in DEMO_TENANTS:
        tenant_id = uuid.UUID(tenant.tenant_id)
        session.add(Tenant(id=tenant_id, name=tenant.name))
        session.flush()
        chunks[tenant.folder] = 0
        for path in sorted((docs_dir / tenant.folder).glob("*.md")):
            document = Document(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                filename=path.name,
                content_type="text/markdown",
                # Read in place: the evaluation never writes to the upload folder.
                storage_path=str(path),
                status=DocumentStatus.PROCESSING,
                uploaded_by="eval",
            )
            session.add(document)
            session.flush()
            count = index_document(session, document)
            if count == 0:
                raise ValueError(f"{path} has no extractable text")
            document.status = DocumentStatus.READY
            chunks[tenant.folder] += count
    session.commit()
    return chunks


def build_corpus(url: str, docs_dir: Path = DEMO_DOCS_DIR) -> dict[str, int]:
    """Reset the evaluation database and load the demo corpus into it."""
    reset_database(url)
    engine = create_engine(url, poolclass=NullPool)
    try:
        with Session(engine) as session:
            return load_demo_corpus(session, docs_dir)
    finally:
        engine.dispose()
