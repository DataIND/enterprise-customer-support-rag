"""Asynchronous document ingestion: parse, chunk, embed, store."""

import asyncio
import os
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete

from app.db.models import Document, DocumentChunk, DocumentStatus
from app.db.session import SessionLocal
from app.rag.chunking import chunk_text, count_tokens
from app.rag.providers import get_embedding_provider
from app.tasks.celery_app import celery_app


def _pdf_converter():
    """Build a Docling converter, using baked model artifacts when present."""
    from docling.document_converter import DocumentConverter

    artifacts = os.environ.get("DOCLING_ARTIFACTS_PATH")
    if not artifacts:
        return DocumentConverter()

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import PdfFormatOption

    options = PdfPipelineOptions(artifacts_path=artifacts)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _read_text(path: Path) -> str:
    """Extract text from supported files using Docling for PDFs."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        result = _pdf_converter().convert(str(path))
        return result.document.export_to_markdown()
    raise ValueError(f"Unsupported file type for ingestion: {suffix}")


async def _embed_chunks(chunks: list[str]) -> list[list[float]]:
    provider = get_embedding_provider()
    return await provider.embed(chunks)


@celery_app.task(name="ingest_document", bind=True, max_retries=3)
def ingest_document(self, document_id: str) -> dict:
    """Parse, chunk, embed, and persist a document within its tenant scope."""
    db = SessionLocal()
    try:
        document = db.get(Document, UUID(document_id))
        if document is None:
            return {"status": "missing", "document_id": document_id}

        document.status = DocumentStatus.PROCESSING
        document.error_message = None
        db.commit()

        text = _read_text(Path(document.storage_path))
        chunks = chunk_text(text)
        if not chunks:
            document.status = DocumentStatus.FAILED
            document.error_message = "No extractable text"
            db.commit()
            return {"status": "failed", "reason": "empty"}

        embeddings = asyncio.run(_embed_chunks(chunks))

        # Replace prior chunks for idempotent re-ingestion.
        db.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
        )

        for index, (content, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
            db.add(
                DocumentChunk(
                    tenant_id=document.tenant_id,
                    document_id=document.id,
                    chunk_index=index,
                    content=content,
                    embedding=embedding,
                    token_count=count_tokens(content),
                )
            )

        document.status = DocumentStatus.READY
        db.commit()
        return {
            "status": "ready",
            "document_id": document_id,
            "chunks": len(chunks),
        }
    except Exception as exc:  # noqa: BLE001 - record status, then retry or finish
        db.rollback()
        retrying = self.request.retries < self.max_retries
        document = db.get(Document, UUID(document_id))
        if document is not None:
            if retrying:
                document.status = DocumentStatus.PROCESSING
                document.error_message = None
            else:
                document.status = DocumentStatus.FAILED
                document.error_message = str(exc)
            db.commit()
        if retrying:
            raise self.retry(exc=exc, countdown=30) from exc
        raise
    finally:
        db.close()
