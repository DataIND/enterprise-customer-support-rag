"""The LangChain RAG chain, the tenant retriever, and result mapping, without a database."""

from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.chain import ABSTAIN_MESSAGE, SYSTEM_PROMPT, build_rag_chain, strip_reasoning
from app.rag.retriever import TenantRetriever
from app.rag.search import RetrievedChunk
from app.services.rag import to_source
from tests.fakes import HashEmbeddings, RecordingChatModel


class StubRetriever(BaseRetriever):
    """Returns fixed documents and records the queries it was asked."""

    documents: list[Document] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)

    def _get_relevant_documents(self, query, *, run_manager):  # pragma: no cover
        raise NotImplementedError

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        self.queries.append(query)
        return self.documents


def _document(content: str, filename: str = "refunds.txt") -> Document:
    return Document(
        page_content=content,
        metadata={
            "chunk_id": str(uuid4()),
            "document_id": str(uuid4()),
            "tenant_id": str(uuid4()),
            "filename": filename,
            "score": 0.91,
        },
    )


async def test_abstains_without_calling_the_model_when_nothing_is_retrieved() -> None:
    model = RecordingChatModel()
    retriever = StubRetriever(documents=[])

    output = await build_rag_chain(retriever, model).ainvoke({"question": "Who won the cup?"})

    assert output == {
        "question": "Who won the cup?",
        "documents": [],
        "answer": ABSTAIN_MESSAGE,
        "abstained": True,
    }
    assert retriever.queries == ["Who won the cup?"]
    assert model.calls == []


async def test_answers_from_retrieved_context() -> None:
    model = RecordingChatModel(answer="Within 14 days.")
    documents = [_document("Refunds are issued within 14 days."), _document("Shipping is free.")]
    retriever = StubRetriever(documents=documents)

    output = await build_rag_chain(retriever, model).ainvoke({"question": "Refund time?"})

    assert output["answer"] == "Within 14 days."
    assert output["abstained"] is False
    assert output["documents"] == documents
    [messages] = model.calls
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == SYSTEM_PROMPT
    assert isinstance(messages[1], HumanMessage)
    assert "[Source 1]\nRefunds are issued within 14 days." in messages[1].content
    assert "[Source 2]\nShipping is free." in messages[1].content
    assert "Question: Refund time?" in messages[1].content


async def test_context_with_braces_is_passed_through_literally() -> None:
    model = RecordingChatModel()
    retriever = StubRetriever(documents=[_document("Use the {order_id} field.")])

    await build_rag_chain(retriever, model).ainvoke({"question": "Which field?"})

    assert "Use the {order_id} field." in model.prompts[0]


async def test_reasoning_blocks_are_removed_from_the_answer() -> None:
    model = RecordingChatModel(answer="<think>\nThe user wants...\n</think>\n\nWithin 14 days.")
    retriever = StubRetriever(documents=[_document("Refunds: 14 days.")])

    output = await build_rag_chain(retriever, model).ainvoke({"question": "Refund time?"})

    assert output["answer"] == "Within 14 days."


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Plain answer.", "Plain answer."),
        ("<think>a</think>Answer", "Answer"),
        ("<THINK>a</THINK> Answer", "Answer"),
        ("Answer <think>unfinished", "Answer"),
    ],
)
def test_strip_reasoning(raw: str, clean: str) -> None:
    assert strip_reasoning(raw) == clean


async def test_tenant_retriever_searches_only_its_tenant(monkeypatch) -> None:
    tenant_id = uuid4()
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        tenant_id=tenant_id,
        filename="refunds.txt",
        content="Refunds are issued within 14 days.",
        score=0.82,
    )
    searches: list[dict] = []

    class FakeSearch:
        def __init__(self, db) -> None:
            pass

        async def search(self, **kwargs):
            searches.append(kwargs)
            return [chunk]

    monkeypatch.setattr("app.rag.retriever.Retriever", FakeSearch)
    embeddings = HashEmbeddings()
    retriever = TenantRetriever(
        session=Mock(spec=AsyncSession), tenant_id=tenant_id, embeddings=embeddings
    )

    [document] = await retriever.ainvoke("refund time")

    assert searches[0]["tenant_id"] == tenant_id
    assert searches[0]["query_embedding"] == embeddings.embed_query("refund time")
    assert document.page_content == chunk.content
    assert document.metadata == {
        "chunk_id": str(chunk.chunk_id),
        "document_id": str(chunk.document_id),
        "tenant_id": str(tenant_id),
        "filename": "refunds.txt",
        "score": 0.82,
    }


def test_tenant_retriever_requires_a_tenant() -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        TenantRetriever(session=Mock(spec=AsyncSession), embeddings=HashEmbeddings())  # type: ignore[call-arg]


def test_tenant_retriever_is_async_only() -> None:
    retriever = TenantRetriever(
        session=Mock(spec=AsyncSession), tenant_id=uuid4(), embeddings=HashEmbeddings()
    )
    with pytest.raises(NotImplementedError):
        retriever.invoke("question")


def test_documents_map_to_api_sources() -> None:
    document = _document("x" * 400, filename="policy.pdf")

    source = to_source(document)

    assert source.document_id == UUID(document.metadata["document_id"])
    assert source.chunk_id == UUID(document.metadata["chunk_id"])
    assert source.filename == "policy.pdf"
    assert source.score == 0.91
    assert source.excerpt == "x" * 280
