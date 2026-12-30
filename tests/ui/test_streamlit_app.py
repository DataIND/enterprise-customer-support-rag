"""Drive the Streamlit app with Streamlit's AppTest and a fake API client.

Skipped when Streamlit is not installed (``pip install -r ui/requirements.txt``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

import ui.client
from ui.client import Answer, ApiError, DocumentInfo, DocumentPage, Session, Source
from ui.demo import DEMO_TENANTS

APP = str(Path(__file__).resolve().parents[2] / "ui" / "streamlit_app.py")
ACME = DEMO_TENANTS[0]


class FakeClient:
    """Stands in for RagApiClient; class attributes hold what the API would do."""

    healthy: ClassVar[bool] = True
    login_error: ClassVar[ApiError | None] = None
    answer: ClassVar[Answer]
    documents: ClassVar[list[DocumentInfo]] = []
    calls: ClassVar[list[tuple[str, Any]]] = []

    def __init__(self, base_url: str, token: str | None = None, **_: Any) -> None:
        self.token = token

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def health(self) -> bool:
        return self.healthy

    def login(self, tenant_id: str, role: str, user_id: str) -> Session:
        self.calls.append(("login", (tenant_id, role, user_id)))
        if self.login_error:
            raise self.login_error
        return Session(access_token="jwt", tenant_id=tenant_id, role=role)

    def ask(self, question: str) -> Answer:
        self.calls.append(("ask", (question, self.token)))
        return self.answer

    def list_documents(self, **_: Any) -> DocumentPage:
        return DocumentPage(items=list(self.documents), total=len(self.documents))


@pytest.fixture(autouse=True)
def fake_api(monkeypatch: pytest.MonkeyPatch) -> type[FakeClient]:
    monkeypatch.setattr(ui.client, "RagApiClient", FakeClient)
    FakeClient.healthy = True
    FakeClient.login_error = None
    FakeClient.calls = []
    FakeClient.documents = []
    FakeClient.answer = Answer(
        answer="Refunds are issued within 14 days.",
        abstained=False,
        sources=[Source("d1", "c1", "billing-and-refunds.md", 0.83, "Refunds within 14 days.")],
        latency_ms=420.0,
    )
    return FakeClient


def _signed_in(role: str = "agent") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=10).run()
    at.sidebar.selectbox[0].select(ACME.name)
    at.sidebar.selectbox[1].select(role)
    at.sidebar.button[0].click().run()
    assert not at.exception
    return at


def _all_text(at: AppTest) -> str:
    """Markdown and captions as a reader sees them (escape backslashes removed)."""
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    return "\n".join(str(p) for p in parts).replace("\\", "")


def test_signed_out_shows_the_welcome_and_api_status() -> None:
    at = AppTest.from_file(APP, default_timeout=10).run()

    assert not at.exception
    assert at.header[0].value == "Enterprise Customer Support RAG"
    assert "🟢" in _all_text(at)
    assert [b.label for b in at.sidebar.button] == ["Sign in"]


def test_unreachable_api_is_flagged(fake_api: type[FakeClient]) -> None:
    fake_api.healthy = False

    at = AppTest.from_file(APP, default_timeout=10).run()

    assert "not reachable" in _all_text(at)


def test_sign_in_uses_the_demo_tenant_and_offers_sample_questions(
    fake_api: type[FakeClient],
) -> None:
    at = _signed_in("admin")

    assert fake_api.calls[0] == ("login", (ACME.tenant_id, "admin", "demo-user"))
    assert [t.label for t in at.tabs] == ["💬 Ask", "📄 Documents"]
    labels = [b.label for b in at.button]
    assert all(q in labels for q in ACME.sample_questions)


def test_failed_sign_in_shows_the_api_message(fake_api: type[FakeClient]) -> None:
    fake_api.login_error = ApiError("Cannot reach the API at http://api:8000. Is it running?")

    at = AppTest.from_file(APP, default_timeout=10).run()
    at.sidebar.button[0].click().run()

    assert "session" not in at.session_state
    assert "Cannot reach the API" in at.sidebar.error[0].value


def test_question_shows_the_answer_with_sources_and_latency(fake_api: type[FakeClient]) -> None:
    at = _signed_in()

    at.chat_input[0].set_value("How long do refunds take?").run()

    assert not at.exception
    assert fake_api.calls[-1] == ("ask", ("How long do refunds take?", "jwt"))
    text = _all_text(at)
    assert "Refunds are issued within 14 days." in text
    assert "1 source(s) · 420 ms" in text
    assert "billing-and-refunds.md" in text
    assert "0.830" in text


def test_sample_question_button_asks_it(fake_api: type[FakeClient]) -> None:
    at = _signed_in()

    next(b for b in at.button if b.label == ACME.sample_questions[1]).click().run()

    assert ("ask", (ACME.sample_questions[1], "jwt")) in fake_api.calls
    assert len(at.session_state.history) == 1


def test_abstained_answer_is_shown_as_a_warning_without_sources(
    fake_api: type[FakeClient],
) -> None:
    fake_api.answer = Answer("I could not find this in the knowledge base.", True, [], 35.0)
    at = _signed_in()

    at.chat_input[0].set_value("Weather in Paris?").run()

    assert at.warning[0].value == "I could not find this in the knowledge base."
    assert "model was not called" in _all_text(at)
    assert not at.expander


def test_viewer_cannot_upload_and_sees_the_document_table(fake_api: type[FakeClient]) -> None:
    fake_api.documents = [
        DocumentInfo("d1", "billing-and-refunds.md", "ready", ACME.tenant_id, None, None),
        DocumentInfo("d2", "broken.pdf", "failed", ACME.tenant_id, "No text found", None),
    ]

    at = _signed_in("viewer")

    assert "cannot upload" in at.info[0].value
    rows = at.dataframe[0].value
    assert list(rows["File"]) == ["billing-and-refunds.md", "broken.pdf"]
    assert list(rows["Error"]) == ["", "No text found"]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["✅ ready"] == "1"
    assert metrics["❌ failed"] == "1"


def test_sign_out_clears_the_session_and_history() -> None:
    at = _signed_in()
    at.chat_input[0].set_value("How long do refunds take?").run()

    next(b for b in at.sidebar.button if b.label == "Sign out").click().run()

    assert "session" not in at.session_state
    assert at.session_state.history == []
    assert at.header[0].value == "Enterprise Customer Support RAG"


def test_source_excerpts_are_shown_literally_not_as_markdown(fake_api: type[FakeClient]) -> None:
    fake_api.answer = Answer(
        "Within 14 days.",
        False,
        [Source("d1", "c1", "refunds.md", 0.8, "# Refunds\n| plan | days |\nSee *terms*.")],
        10.0,
    )
    at = _signed_in()

    at.chat_input[0].set_value("Refunds?").run()

    excerpt = next(m.value for m in at.markdown if "Refunds" in m.value and "plan" in m.value)
    assert excerpt.startswith("\\# Refunds")
    assert "\\| plan \\| days \\|" in excerpt
    assert "\\*terms\\*" in excerpt


def test_conversation_keeps_every_turn_in_order() -> None:
    at = _signed_in()
    at.chat_input[0].set_value("First question").run()
    at.chat_input[0].set_value("Second question").run()

    questions = [m.value for m in at.markdown if m.value in {"First question", "Second question"}]
    assert questions == ["First question", "Second question"]
    assert len(at.session_state.history) == 2
