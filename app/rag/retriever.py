"""LangChain retriever bound to one tenant."""

from uuid import UUID

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.search import RetrievedChunk, Retriever


class TenantRetriever(BaseRetriever):
    """Embed the question and run the tenant-scoped pgvector search.

    The tenant is a required field, fixed when the retriever is built from the
    caller's JWT, so a search without a tenant cannot be expressed.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session: AsyncSession
    tenant_id: UUID
    embeddings: Embeddings
    top_k: int | None = None
    threshold: float | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("TenantRetriever is async-only; use ainvoke().")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        query_embedding = await self.embeddings.aembed_query(query)
        chunks = await Retriever(self.session).search(
            tenant_id=self.tenant_id,
            query_embedding=query_embedding,
            top_k=self.top_k,
            threshold=self.threshold,
        )
        return [to_document(chunk) for chunk in chunks]


def to_document(chunk: RetrievedChunk) -> Document:
    """Wrap a chunk as a LangChain document, keeping what the API returns as a source."""
    return Document(
        id=str(chunk.chunk_id),
        page_content=chunk.content,
        metadata={
            "chunk_id": str(chunk.chunk_id),
            "document_id": str(chunk.document_id),
            "tenant_id": str(chunk.tenant_id),
            "filename": chunk.filename,
            "score": chunk.score,
        },
    )
