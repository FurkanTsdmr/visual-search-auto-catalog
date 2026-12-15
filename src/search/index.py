"""FAISS index over normalised CLIP embeddings (inner product = cosine similarity)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def build_index(embeddings: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings, dtype="float32"))
    return index


def save_index(index, path: str | Path) -> None:
    import faiss

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: str | Path):
    import faiss

    return faiss.read_index(str(path))


def search(index, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, ids) arrays of shape (n_queries, k)."""
    q = np.ascontiguousarray(np.atleast_2d(queries), dtype="float32")
    return index.search(q, k)
