"""Celery application configuration."""

from typing import Any

from celery import Celery
from celery.signals import worker_process_shutdown

from app.core.config import settings
from app.core.tracing import flush

celery_app = Celery(
    "enterprise_customer_support_rag",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.tasks.ingestion"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


@worker_process_shutdown.connect
def _flush_traces(**_kwargs: Any) -> None:
    """Send any queued LangSmith runs before a worker process exits."""
    flush()
