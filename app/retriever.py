from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub.constants import HF_HUB_CACHE

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = None


def get_model():
    global model

    if model is None:
        cache_path = (
            Path(HF_HUB_CACHE)
            / f"models--{MODEL_NAME.replace('/', '--')}"
            / "snapshots"
        )

        snapshots = (
            [path for path in cache_path.iterdir() if path.is_dir()]
            if cache_path.exists()
            else []
        )

        if not snapshots:
            raise RuntimeError(
                f"Embedding model '{MODEL_NAME}' was not found "
                "in the local Hugging Face cache. "
                "Download the model before running the application."
            )

        model_path = max(
            snapshots,
            key=lambda path: path.stat().st_mtime
        )

        model = SentenceTransformer(
            str(model_path),
            local_files_only=True
        )

    return model


def create_index(chunks):
    if not chunks:
        raise ValueError("Cannot create an index without text chunks.")

    embeddings = get_model().encode(chunks)
    embeddings = np.array(embeddings, dtype="float32")

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def retrieve_chunks(query, chunks, index, top_k=3):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be an integer greater than zero.")

    query_embedding = get_model().encode([query])
    query_embedding = np.array(query_embedding, dtype="float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, position in zip(scores[0], indices[0]):
        results.append({
            "text": chunks[position],
            "score": float(score)
        })

    return results