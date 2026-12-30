"""Streamlit demo UI for the support RAG API.

Run from the repository root (``python -m`` puts the root on ``sys.path``)::

    python -m streamlit run ui/streamlit_app.py

The app calls the API from the Streamlit server process, so the browser never holds
the JWT and the API needs no CORS settings.
"""

from __future__ import annotations

import os
import re
from typing import Any

import streamlit as st

from ui.client import Answer, ApiError, DocumentInfo, RagApiClient, Session
from ui.demo import DEMO_TENANTS, tenant_by_id

API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000")
ROLES = ("agent", "admin", "viewer")
UPLOAD_ROLES = {"admin", "agent"}
CUSTOM_TENANT = "Custom tenant ID"
STATUS_ICONS = {"pending": "🕓", "processing": "⚙️", "ready": "✅", "failed": "❌"}


def main() -> None:
    st.set_page_config(page_title="Support RAG Assistant", page_icon="💬", layout="wide")
    st.session_state.setdefault("history", [])
    _sidebar()

    session: Session | None = st.session_state.get("session")
    if session is None:
        _welcome()
        return

    ask_tab, docs_tab = st.tabs(["💬 Ask", "📄 Documents"])
    with docs_tab:
        _documents(session)
    with ask_tab:
        _ask(session)


def _client(session: Session | None = None) -> RagApiClient:
    return RagApiClient(API_URL, session.access_token if session else None)


# ---------------------------------------------------------------- sidebar


def _sidebar() -> None:
    with st.sidebar:
        st.title("💬 Support RAG")
        with _client() as client:
            healthy = client.health()
        if healthy:
            st.caption(f"API: {API_URL} 🟢")
        else:
            st.caption(f"API: {API_URL} 🔴 not reachable")

        session: Session | None = st.session_state.get("session")
        if session is None:
            _sign_in_form()
        else:
            _signed_in(session)


def _sign_in_form() -> None:
    st.subheader("Sign in")
    names = [t.name for t in DEMO_TENANTS] + [CUSTOM_TENANT]
    choice = st.selectbox("Tenant", names)
    custom_id = ""
    if choice == CUSTOM_TENANT:
        custom_id = st.text_input("Tenant ID (UUID)").strip()
    role = st.selectbox("Role", ROLES, help="Viewers can ask but not upload.")
    user_id = st.text_input("User ID", value="demo-user")

    if st.button("Sign in", type="primary", width="stretch"):
        tenant = next((t for t in DEMO_TENANTS if t.name == choice), None)
        tenant_id = tenant.tenant_id if tenant else custom_id
        if not tenant_id:
            st.error("Enter a tenant ID.")
            return
        try:
            with _client() as client:
                session = client.login(tenant_id, role, user_id or "demo-user")
        except ApiError as exc:
            st.error(exc.message)
            return
        st.session_state.session = session
        st.session_state.history = []
        st.rerun()

    st.caption(
        "Tokens come from the API's development route `POST /api/v1/chat/token`. "
        "Each tenant only sees its own documents."
    )


def _signed_in(session: Session) -> None:
    tenant = tenant_by_id(session.tenant_id)
    st.markdown(f"**Tenant:** {tenant.name if tenant else session.tenant_id}")
    st.markdown(f"**Role:** `{session.role}`")
    if st.button("Sign out", width="stretch"):
        st.session_state.pop("session", None)
        st.session_state.history = []
        st.rerun()
    if st.session_state.history and st.button("Clear chat", width="stretch"):
        st.session_state.history = []
        st.rerun()


def _welcome() -> None:
    st.header("Enterprise Customer Support RAG")
    st.markdown(
        """
Ask questions about a tenant's knowledge base and get answers grounded in its
documents, with citations. When nothing relevant is found, the assistant says so
instead of guessing.

1. Load the demo documents once: `make seed`
2. Pick a tenant and role in the sidebar and sign in.
3. Ask a question, or upload your own `.txt`, `.md` or `.pdf` files.

Try signing in as **Globex Retail** and asking about Acme's API rate limits:
the answer abstains, because one tenant never sees another tenant's documents.
"""
    )


# ---------------------------------------------------------------- ask


def _ask(session: Session) -> None:
    tenant = tenant_by_id(session.tenant_id)
    history: list[dict[str, Any]] = st.session_state.history
    pending = st.session_state.pop("pending_question", None)

    if tenant and not history and not pending:
        st.caption("Try one of these:")
        columns = st.columns(2)
        for index, question in enumerate(tenant.sample_questions):
            if columns[index % 2].button(question, width="stretch"):
                st.session_state.pending_question = question
                st.rerun()

    # Messages go in a container placed above the input, so the newest answer
    # appears under the previous ones and the input stays at the bottom.
    messages = st.container()
    question = st.chat_input("Ask a support question") or pending

    with messages:
        for turn in history:
            _render_turn(turn)
        if not question:
            return
        with st.chat_message("user"):
            st.markdown(_escape_markdown(question))
        with st.chat_message("assistant"):
            answer: Answer | None = None
            error: str | None = None
            with st.spinner("Searching the knowledge base…"):
                try:
                    with _client(session) as client:
                        answer = client.ask(question)
                except ApiError as exc:
                    error = exc.message
            _render_answer(answer, error)
    history.append({"question": question, "answer": answer, "error": error})


def _render_turn(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(_escape_markdown(turn["question"]))
    with st.chat_message("assistant"):
        _render_answer(turn.get("answer"), turn.get("error"))


def _render_answer(answer: Answer | None, error: str | None) -> None:
    if error or answer is None:
        st.error(error or "No answer.")
        return

    if answer.abstained:
        st.warning(answer.answer, icon="🤚")
        st.caption(
            f"Abstained: no document passed the similarity threshold, so the model "
            f"was not called · {answer.latency_ms:,.0f} ms"
        )
        return

    st.markdown(answer.answer)
    st.caption(f"{len(answer.sources)} source(s) · {answer.latency_ms:,.0f} ms")
    with st.expander("Sources"):
        for source in answer.sources:
            st.markdown(
                f"**{_escape_markdown(source.filename)}** · similarity `{source.score:.3f}`"
            )
            with st.container(border=True):
                st.markdown(_escape_markdown(source.excerpt))


_MARKDOWN_CHARS = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<])")


def _escape_markdown(text: str) -> str:
    """Show document text literally: a '# heading' in a source is not a page heading."""
    lines = (_MARKDOWN_CHARS.sub(r"\\\1", line) for line in text.splitlines())
    return "  \n".join(lines)


# ---------------------------------------------------------------- documents


def _documents(session: Session) -> None:
    if session.role in UPLOAD_ROLES:
        _upload(session)
    else:
        st.info("Your role (viewer) can ask questions but cannot upload documents.")
    _document_table(session)


def _upload(session: Session) -> None:
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Upload documents (.txt, .md, .pdf)",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button("Upload", type="primary")
    if submitted and files:
        notes: list[tuple[bool, str]] = []
        with _client(session) as client:
            for file in files:
                try:
                    document = client.upload(file.name, file.getvalue(), file.type)
                except ApiError as exc:
                    notes.append((False, f"{file.name}: {exc.message}"))
                else:
                    note = f"{document.filename}: uploaded, ingestion {document.status}."
                    notes.append((True, note))
        # Kept in the session so the messages survive the rerun that starts auto-refresh.
        st.session_state.upload_notes = notes

    for ok, note in st.session_state.get("upload_notes", []):
        (st.success if ok else st.error)(note)


def _document_table(session: Session) -> None:
    # While anything is still being ingested, refresh the table every few seconds.
    interval = 3 if st.session_state.get("docs_in_progress") else None
    st.fragment(run_every=interval)(_render_documents)(session)


def _render_documents(session: Session) -> None:
    header, button = st.columns([4, 1])
    header.subheader("Knowledge base")
    if button.button("Refresh", width="stretch"):
        st.rerun(scope="fragment")

    try:
        with _client(session) as client:
            page = client.list_documents()
    except ApiError as exc:
        st.error(exc.message)
        return

    in_progress = any(d.in_progress for d in page.items)
    if in_progress != st.session_state.get("docs_in_progress", False):
        st.session_state.docs_in_progress = in_progress
        st.rerun()  # restart the fragment with or without auto-refresh

    if not page.items:
        st.caption("No documents yet. Upload one above, or run `make seed`.")
        return

    counts = {status: 0 for status in STATUS_ICONS}
    for document in page.items:
        counts[document.status] = counts.get(document.status, 0) + 1
    for column, (status, count) in zip(st.columns(4), counts.items(), strict=False):
        column.metric(f"{STATUS_ICONS[status]} {status}", count)

    st.dataframe(
        [_row(d) for d in page.items],
        hide_index=True,
        width="stretch",
    )
    if page.total > len(page.items):
        st.caption(f"Showing the newest {len(page.items)} of {page.total} documents.")


def _row(document: DocumentInfo) -> dict[str, str]:
    return {
        "File": document.filename,
        "Status": f"{STATUS_ICONS.get(document.status, '')} {document.status}",
        "Uploaded": document.created_at.strftime("%Y-%m-%d %H:%M") if document.created_at else "",
        "Error": document.error_message or "",
        "ID": document.id,
    }


main()
