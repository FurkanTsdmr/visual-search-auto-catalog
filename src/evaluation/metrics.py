"""Retrieval metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def hit_rate_at_k(query_labels: Sequence, retrieved_labels: Sequence[Sequence], k: int = 10) -> float:
    """Share of queries with at least one same-label item in the top-k results (a.k.a. Recall@k)."""
    hits = [q in list(r)[:k] for q, r in zip(query_labels, retrieved_labels)]
    return float(np.mean(hits)) if hits else 0.0


def precision_at_k(query_labels: Sequence, retrieved_labels: Sequence[Sequence], k: int = 10) -> float:
    """Mean share of the top-k results that carry the query's label."""
    scores = [np.mean([lbl == q for lbl in list(r)[:k]]) for q, r in zip(query_labels, retrieved_labels)]
    return float(np.mean(scores)) if scores else 0.0
