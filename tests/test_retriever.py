import numpy as np 
import pytest 

import app.retriever as retriever

class FakeModel:
    def encode(self, texts):
        return np.array(
            [[1.0, 0.0] for _ in texts],
            dtype="float32"
        )

def test_create_index():
    retriever.model = FakeModel()

    chunks = ["Python is useful.", "Docker runs containers."]
    index = retriever.create_index(chunks)

    assert index.ntotal == 2
    assert index.d == 2

def test_retrieve_chunks_rejects_empty_query():
    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.retrieve_chunks("", ["Some text"], None)

def test_create_index_rejects_empty_chunks():
    with pytest.raises(ValueError, match="without text chunks"):
        retriever.create_index([])

def test_retriever_vhunks_returns_top_results():
    retriever.model = FakeModel()

    chunks = [
        "Python is a programming language.",
        "Docker packages applications into containeres.",
        "FAISS performs similarity search."
    ]

    index = retriever.create_index(chunks)

    results = retriever.retrieve_chunks(
        "Tell me about programming.",
        chunks,
        index,
        top_k=2
    )

    assert len(results) == 2
    assert all("text" in result for result in results)
    assert all("score" in result for result in results)

def test_retrieve_chunks_limits_results():
    retriever.model = FakeModel()

    chunks = ["First document.", "Second document."]

    index = retriever.create_index(chunks)

    results = retriever.retrieve_chunks(
        "Find documents.",
        chunks,
        index,
        top_k=5
    )

    assert len(results) == 2

def test_retrieve_chunks_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="greater than zero"):
        retriever.retrieve_chunks("Python", ["Some text"], None, top_k=0)