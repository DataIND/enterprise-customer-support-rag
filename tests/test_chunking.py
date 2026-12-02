"""Token-window chunking tests."""

import pytest

from app.rag.chunking import chunk_text, count_tokens


def test_chunk_text_empty() -> None:
    assert chunk_text("") == []
    assert chunk_text("  \n\t") == []


def test_chunk_text_token_windows_overlap() -> None:
    text = " ".join(f"word{i:03d}" for i in range(40))
    chunks = chunk_text(text, chunk_size=10, overlap=3)
    assert len(chunks) >= 2
    assert all(count_tokens(chunk) <= 10 for chunk in chunks)
    assert count_tokens(text) > 10


def test_chunk_text_short_text_is_one_window() -> None:
    text = "Reset the customer password from the admin console."
    chunks = chunk_text(text, chunk_size=50, overlap=5)
    assert chunks == [text]


def test_chunk_text_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)
