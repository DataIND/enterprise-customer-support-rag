"""Token-window chunking for ingestion."""

from functools import lru_cache

from app.core.config import settings

TOKEN_ENCODING = "cl100k_base"


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken

    return tiktoken.get_encoding(TOKEN_ENCODING)


def count_tokens(text: str) -> int:
    """Return the cl100k token count for text."""
    if not text:
        return 0
    return len(_encoding().encode(text))


def chunk_text(
    text: str,
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping token windows.

    ``chunk_size`` and ``overlap`` are token counts. They default to
    ``CHUNK_SIZE`` and ``CHUNK_OVERLAP``.
    """
    size = chunk_size or settings.CHUNK_SIZE
    ov = overlap if overlap is not None else settings.CHUNK_OVERLAP
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if ov < 0 or ov >= size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    normalized = text.strip()
    if not normalized:
        return []

    tokens = _encoding().encode(normalized)
    if not tokens:
        return []

    chunks: list[str] = []
    start = 0
    total = len(tokens)
    while start < total:
        end = min(start + size, total)
        piece = _encoding().decode(tokens[start:end]).strip()
        if piece:
            chunks.append(piece)
        if end == total:
            break
        start = end - ov
    return chunks
