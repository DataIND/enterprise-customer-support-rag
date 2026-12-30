"""Load the demo knowledge base through the API.

Uploads ``knowledge/demo/<tenant>/`` to each demo tenant in ``ui/demo.py`` and waits for
ingestion to finish. It uses the API, not the database, so it exercises the same upload,
Celery and embedding path as a real client. Run it with the stack up::

    python -m scripts.seed_demo            # or: make seed
    python -m scripts.seed_demo --api-url http://localhost:8000 --timeout 600

Re-running is safe: a file the tenant already has is skipped unless its last ingestion
failed. Exit code 1 means something failed or did not finish in time.
"""

from __future__ import annotations

import argparse
import mimetypes
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from ui.client import ApiError, DocumentInfo, RagApiClient
from ui.demo import DEMO_DOCS_DIR, DEMO_TENANTS, DemoTenant

SEED_USER = "seed-script"
POLL_SECONDS = 2.0


def seed_tenant(
    client: RagApiClient, tenant: DemoTenant, docs_dir: Path, log: Callable[[str], None]
) -> list[str]:
    """Upload the tenant's missing documents and return the IDs that were uploaded."""
    existing = {d.filename: d for d in client.list_documents(limit=100).items}
    uploaded: list[str] = []
    for path in sorted((docs_dir / tenant.folder).glob("*")):
        if not path.is_file():
            continue
        previous = existing.get(path.name)
        if previous is not None and previous.status != "failed":
            log(f"  = {path.name} (already {previous.status})")
            continue
        content_type = mimetypes.guess_type(path.name)[0] or "text/plain"
        document = client.upload(path.name, path.read_bytes(), content_type)
        uploaded.append(document.id)
        log(f"  + {path.name} ({document.status})")
    return uploaded


def wait_for_ingestion(
    client: RagApiClient,
    document_ids: Sequence[str],
    *,
    timeout: float,
    log: Callable[[str], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[DocumentInfo]:
    """Poll until every document is ready or failed; return the final states."""
    deadline = clock() + timeout
    pending = list(document_ids)
    finished: dict[str, DocumentInfo] = {}
    while pending:
        for document_id in list(pending):
            document = client.get_document(document_id)
            if not document.in_progress:
                finished[document_id] = document
                pending.remove(document_id)
                mark = "✓" if document.status == "ready" else "✗"
                detail = f": {document.error_message}" if document.error_message else ""
                log(f"  {mark} {document.filename} {document.status}{detail}")
        if pending and clock() >= deadline:
            for document_id in pending:
                finished[document_id] = client.get_document(document_id)
            log(f"  ! {len(pending)} document(s) still processing after {timeout:.0f}s")
            break
        if pending:
            sleep(POLL_SECONDS)
    return [finished[d] for d in document_ids]


def wait_for_api(
    api_url: str,
    *,
    timeout: float,
    log: Callable[[str], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Wait until ``GET /health`` answers, so ``make demo`` can run right after ``make up``."""
    deadline = clock() + timeout
    with RagApiClient(api_url, timeout=5) as client:
        while not client.health():
            if clock() >= deadline:
                return False
            log(f"Waiting for the API at {api_url} ...")
            sleep(POLL_SECONDS * 2)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-url", default=os.environ.get("RAG_API_URL", "http://localhost:8000"))
    parser.add_argument("--docs-dir", type=Path, default=DEMO_DOCS_DIR)
    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="seconds to wait for ingestion (the first run may wait for Ollama to load)",
    )
    parser.add_argument(
        "--api-timeout",
        type=float,
        default=300,
        help="seconds to wait for the API to come up (Compose pulls models on first start)",
    )
    parser.add_argument("--no-wait", action="store_true", help="upload and exit")
    args = parser.parse_args(argv)
    log = print

    if not wait_for_api(args.api_url, timeout=args.api_timeout, log=log):
        log(f"The API at {args.api_url} is not reachable. Start it with `make up`.")
        return 1

    results: list[DocumentInfo] = []
    try:
        for tenant in DEMO_TENANTS:
            log(f"{tenant.name} ({tenant.tenant_id})")
            with RagApiClient(args.api_url) as anonymous:
                session = anonymous.login(tenant.tenant_id, "admin", SEED_USER)
            with RagApiClient(args.api_url, session.access_token) as client:
                uploaded = seed_tenant(client, tenant, args.docs_dir, log)
                if uploaded and not args.no_wait:
                    results += wait_for_ingestion(client, uploaded, timeout=args.timeout, log=log)
    except ApiError as exc:
        log(f"Seeding failed: {exc.message}")
        return 1

    failed = [d for d in results if d.status != "ready"]
    if failed:
        log(f"{len(failed)} document(s) did not become ready. See `make logs` for the worker.")
        return 1
    log("Done. Open the UI at http://localhost:8501 and sign in as a demo tenant.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
