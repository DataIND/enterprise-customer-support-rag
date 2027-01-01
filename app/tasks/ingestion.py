"""Asynchronous document ingestion: parse, chunk, embed, store."""

import os
from pathlib import Path
from typing import Any
from uuid import UUID

from langsmith import traceable
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.core.tracing import trace_scope
from app.db.models import Document, DocumentChunk, DocumentStatus
from app.db.session import SessionLocal
from app.rag.chunking import chunk_text, count_tokens
from app.rag.providers import get_embeddings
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


def _embed_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    # Counts only: document text stays out of the trace.
    return {"chunk_count": len(inputs["chunks"])}


def _embed_outputs(vectors: list[list[float]]) -> dict[str, Any]:
    # Counts only: hundreds of floats per chunk would bloat the trace.
    return {"vector_count": len(vectors), "dimensions": len(vectors[0]) if vectors else 0}


@traceable(
    name="embed_document_chunks",
    run_type="embedding",
    tags=["ingestion"],
    process_inputs=_embed_inputs,
    process_outputs=_embed_outputs,
)
def _embed_chunks(chunks: list[str]) -> list[list[float]]:
    return get_embeddings().embed_documents(chunks)


def index_document(db: Session, document: Document) -> int:
    """Parse, chunk and embed a document, and replace its chunks. Returns the chunk count.

    Returns 0, and changes nothing, when the file has no extractable text. Does not
    commit and does not change the document's status: the caller decides both. The
    Celery task and the offline evaluation both index documents through this function.
    """
    text = _read_text(Path(document.storage_path))
    chunks = chunk_text(text)
    if not chunks:
        return 0

    with trace_scope(
        metadata={
            "document_id": str(document.id),
            "tenant_id": str(document.tenant_id),
            "chunk_count": len(chunks),
        }
    ):
        embeddings = _embed_chunks(chunks)

    # Replace prior chunks for idempotent re-ingestion.
    db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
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
    return len(chunks)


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

        chunk_count = index_document(db, document)
        if chunk_count == 0:
            document.status = DocumentStatus.FAILED
            document.error_message = "No extractable text"
            db.commit()
            return {"status": "failed", "reason": "empty"}

        document.status = DocumentStatus.READY
        db.commit()
        return {
            "status": "ready",
            "document_id": document_id,
            "chunks": chunk_count,
        }
    except Exception as exc:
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
