import pytest

from app.services.chunker import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("   ") == []


def test_short_text_returns_one_chunk():
    result = chunk_text("hello world", chunk_size=100, chunk_overlap=10)
    assert len(result) == 1
    assert result[0].text == "hello world"


def test_long_text_is_split_with_overlap():
    source = "A" * 2500
    result = chunk_text(source, chunk_size=1000, chunk_overlap=150)

    assert len(result) >= 3
    assert result[0].char_start == 0
    assert result[1].char_start < result[0].char_end
    assert all(len(chunk.text) <= 1000 for chunk in result)


def test_chunk_starts_at_word_boundary():
    text = "This is a sentence containing several words for testing our chunking implementation."

    chunks = chunk_text(
        text,
        chunk_size=35,
        chunk_overlap=10,
    )

    for chunk in chunks[1:]:
        assert chunk.text[0].isalnum()
        assert chunk.char_start == text.find(
            chunk.text,
            chunk.char_start
        )


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, chunk_overlap=100)
