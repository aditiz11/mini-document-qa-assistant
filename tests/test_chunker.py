import pytest 
from app.chunker import split_text

def test_split_text_creates_chunks():
    text = " ".join([f"word{i}" for i in range(450)])

    chunks = split_text(text, chunk_size=200, overlap=50)

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 200
    assert len(chunks[1].split()) == 200
    assert len(chunks[2].split()) == 150

def test_split_text_preserves_overlap():
    text = " ".join([f"word{i}" for i in range(250)])

    chunks = split_text(text, chunk_size=200, overlap=50)

    first_words = chunks[0].split()
    second_words = chunks[1].split()

    assert first_words[-50:] == second_words[:50]

def test_split_text_returns_empty_list_for_empty_text():
    assert split_text("") == []

def test_split_text_rejects_invalid_chuck_size():
    with pytest.raises(ValueError):
        split_text("Some text", chunk_size=0)

def test_split_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("Some text", chunk_size=100, overlap=100)

def test_split_text_rejects_non_string_input():
    with pytest.raises(TypeError):
        split_text(None)
