"""Chat and embedding models, served by Ollama through LangChain."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.core.config import settings


def _client_kwargs() -> dict[str, float]:
    return {"timeout": settings.LLM_TIMEOUT_SECONDS}


def get_chat_model() -> BaseChatModel:
    """Chat model for answer generation.

    ``reasoning=False`` turns off qwen3's thinking output, so answers do not
    contain ``<think>`` blocks; the chain still strips any that slip through.
    """
    return ChatOllama(
        model=settings.LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.LLM_TEMPERATURE,
        reasoning=False,
        client_kwargs=_client_kwargs(),
    )


def get_embeddings() -> Embeddings:
    """Embedding model for chunks and questions (must match EMBEDDING_DIMENSIONS)."""
    return OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        client_kwargs=_client_kwargs(),
    )
