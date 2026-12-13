"""RAG service: runs the LangChain chain for one tenant and maps the result for the API."""

from dataclasses import dataclass
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.chain import build_rag_chain
from app.rag.providers import get_chat_model, get_embeddings
from app.rag.retriever import TenantRetriever

EXCERPT_CHARS = 280


@dataclass
class SourceHit:
    """Source reference exposed to API clients."""

    document_id: UUID
    chunk_id: UUID
    filename: str
    score: float
    excerpt: str


@dataclass
class RAGResult:
    """Answer generation result."""

    answer: str
    abstained: bool
    sources: list[SourceHit]


def to_source(document: Document) -> SourceHit:
    """Map a retrieved LangChain document to the source reference the API returns."""
    metadata = document.metadata
    return SourceHit(
        document_id=UUID(metadata["document_id"]),
        chunk_id=UUID(metadata["chunk_id"]),
        filename=metadata["filename"],
        score=float(metadata["score"]),
        excerpt=document.page_content[:EXCERPT_CHARS],
    )


class RAGService:
    """Answers a question for one tenant with the LangChain RAG chain."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        embeddings: Embeddings | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.db = db
        self.embeddings = embeddings or get_embeddings()
        self.chat_model = chat_model or get_chat_model()

    async def answer(self, *, tenant_id: UUID, question: str) -> RAGResult:
        """Generate a grounded answer, or abstain when evidence is weak."""
        retriever = TenantRetriever(
            session=self.db,
            tenant_id=tenant_id,
            embeddings=self.embeddings,
        )
        chain = build_rag_chain(retriever, self.chat_model)
        output = await chain.ainvoke({"question": question})
        return RAGResult(
            answer=output["answer"],
            abstained=output["abstained"],
            sources=[to_source(document) for document in output["documents"]],
        )
