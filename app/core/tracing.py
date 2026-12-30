"""LangSmith tracing for chat and ingestion runs.

Tracing is on only when ``LANGSMITH_TRACING`` is true **and** ``LANGSMITH_API_KEY``
is set. Every traced call goes through :func:`trace_scope`, which passes that
decision to LangSmith explicitly, so a stray ``LANGSMITH_TRACING=true`` in the
shell cannot switch tracing on (or point it at another project) behind the
application's back.
"""

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from langsmith import Client, get_current_run_tree, tracing_context

from app.core.config import settings

logger = logging.getLogger(__name__)


def get_client() -> Client | None:
    """Return the LangSmith client, or ``None`` when tracing is off."""
    return _cached_client()


def reset_client() -> None:
    """Forget the cached client so changed settings take effect (used by tests)."""
    _cached_client.cache_clear()


@lru_cache(maxsize=1)
def _cached_client() -> Client | None:
    if not settings.LANGSMITH_TRACING:
        return None
    api_key = settings.LANGSMITH_API_KEY.get_secret_value()
    if not api_key:
        logger.warning("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is empty; tracing is off.")
        return None
    return Client(api_key=api_key, api_url=settings.LANGSMITH_ENDPOINT)


def tracing_enabled() -> bool:
    """Whether runs are sent to LangSmith."""
    return get_client() is not None


@contextmanager
def trace_scope(*, metadata: Mapping[str, Any] | None = None) -> Iterator[None]:
    """Trace the runs inside this block, or none of them when tracing is off.

    ``metadata`` is attached to every run created inside, including LangChain's
    child runs, so traces can be filtered by tenant or document.
    """
    client = get_client()
    with tracing_context(
        enabled=client is not None,
        client=client,
        project_name=settings.LANGSMITH_PROJECT,
        metadata=dict(metadata or {}),
    ):
        yield


def add_run_metadata(metadata: Mapping[str, Any], *, tags: list[str] | None = None) -> None:
    """Attach metadata (and tags) known only at the end of a run to the current run."""
    run = get_current_run_tree()
    if run is None:  # tracing is off
        return
    run.add_metadata(dict(metadata))
    if tags:
        run.add_tags(tags)


def flush() -> None:
    """Send queued runs before the process exits. No-op when tracing is off."""
    client = get_client()
    if client is not None:
        client.flush()
