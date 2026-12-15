import pytest

from src.evaluation.metrics import hit_rate_at_k, precision_at_k


def test_hit_rate_counts_any_match_in_top_k():
    queries = ["shirt", "shoe"]
    retrieved = [["shirt", "bag"], ["bag", "watch"]]
    assert hit_rate_at_k(queries, retrieved, k=2) == pytest.approx(0.5)


def test_hit_rate_respects_k():
    assert hit_rate_at_k(["shirt"], [["bag", "shirt"]], k=1) == 0.0


def test_precision_at_k():
    queries = ["shirt"]
    retrieved = [["shirt", "shirt", "bag", "bag"]]
    assert precision_at_k(queries, retrieved, k=4) == pytest.approx(0.5)


def test_empty_inputs():
    assert hit_rate_at_k([], [], k=10) == 0.0
    assert precision_at_k([], [], k=10) == 0.0
