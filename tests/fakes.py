"""Deterministic stand-ins for Ollama, built on LangChain's own interfaces."""

import hashlib
import math
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.core.config import settings

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in", "is", "it",
    "my", "of", "on", "or", "the", "to", "what", "when", "with", "you", "your",
}  # fmt: skip


class HashEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words get a high cosine score."""

    def __init__(self, dimensions: int | None = None) -> None:
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS

    def vector(self, text: str) -> list[float]:
        values = [0.0] * self.dimensions
        values[0] = 0.01  # never an all-zero vector, whose cosine distance is undefined
        for word in _WORD.findall(text.lower()):
            if word in _STOPWORDS:
                continue
            index = 1 + int(hashlib.md5(word.encode()).hexdigest(), 16) % (self.dimensions - 1)
            values[index] += 1.0
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vector(text)


class RecordingChatModel(BaseChatModel):
    """Returns a fixed answer and records the messages of every call."""

    answer: str = "Refunds are issued within 14 days."
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.answer))])

    @property
    def prompts(self) -> list[str]:
        """The human message (context and question) of each call."""
        return [str(messages[-1].content) for messages in self.calls]
