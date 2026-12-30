"""Document upload and metadata management."""

import asyncio
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import Document, DocumentStatus, Tenant
from app.tasks.ingestion import ingest_document


class DocumentService:
    """Handles document metadata and ingestion scheduling."""

    def __init__(self, db: AsyncSession, *, upload_dir: str | None = None) -> None:
        self.db = db
        self.upload_dir = Path(upload_dir or settings.UPLOAD_DIR)

    @staticmethod
    def _max_bytes() -> int:
        return settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @staticmethod
    def _validate_name(file: UploadFile) -> None:
        allowed = {
            ext.strip().lower()
            for ext in settings.ALLOWED_UPLOAD_EXTENSIONS.split(",")
            if ext.strip()
        }
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in allowed:
            raise ValueError(f"Unsupported file type: {suffix or '(none)'}")

    def _validate_size(self, size: int | None) -> None:
        if size is not None and size > self._max_bytes():
            raise ValueError(f"File exceeds max size of {settings.MAX_UPLOAD_SIZE_MB} MB")

    async def _ensure_tenant(self, tenant_id: UUID) -> None:
        tenant = await self.db.get(Tenant, tenant_id)
        if tenant is None:
            self.db.add(Tenant(id=tenant_id, name=f"tenant-{tenant_id}"))
            await self.db.flush()

    async def upload(
        self,
        *,
        tenant_id: UUID,
        uploaded_by: str,
        file: UploadFile,
    ) -> Document:
        """Persist upload metadata and enqueue background ingestion."""
        self._validate_name(file)
        # Reject on the declared size before reading the body into memory.
        self._validate_size(file.size)
        content = await file.read()
        self._validate_size(len(content))
        await self._ensure_tenant(tenant_id)

        document_id = uuid.uuid4()
        filename = Path(file.filename or f"{document_id}.bin").name
        storage_path = self.upload_dir / str(tenant_id) / f"{document_id}_{filename}"
        await asyncio.to_thread(_write_file, storage_path, content)

        document = Document(
            id=document_id,
            tenant_id=tenant_id,
            filename=filename,
            content_type=file.content_type,
            storage_path=str(storage_path),
            status=DocumentStatus.PENDING,
            uploaded_by=uploaded_by,
        )
        self.db.add(document)
        await self.db.commit()
        # Read the row back before enqueueing, so the response reports the state at
        # upload time ("pending") however quickly the worker picks the job up.
        await self.db.refresh(document)

        try:
            # Publishing to the broker is blocking network I/O; keep it off the event loop.
            await asyncio.to_thread(ingest_document.delay, str(document.id))
        except Exception as exc:
            document.status = DocumentStatus.FAILED
            document.error_message = f"Failed to enqueue ingestion: {exc}"
            await self.db.commit()
            await self.db.refresh(document)
        return document

    async def get_for_tenant(self, document_id: UUID, tenant_id: UUID) -> Document | None:
        """Fetch a document limited to the caller's tenant."""
        stmt = select(Document).where(
            Document.id == document_id,
            Document.tenant_id == tenant_id,
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_for_tenant(
        self,
        tenant_id: UUID,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Document], int]:
        """Return one page of the tenant's documents, newest first, and the total count."""
        conditions = [Document.tenant_id == tenant_id]
        if status is not None:
            conditions.append(Document.status == status)

        total = await self.db.scalar(select(func.count()).select_from(Document).where(*conditions))
        stmt = (
            select(Document)
            .where(*conditions)
            # id breaks ties so pages stay stable when rows share a timestamp.
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
        documents = list((await self.db.scalars(stmt)).all())
        return documents, total or 0


def _write_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
