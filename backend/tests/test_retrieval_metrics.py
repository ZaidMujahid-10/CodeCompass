
import pytest

from app.services.retrieval_metrics import (
    hit_rate_at_k,
    reciprocal_rank,
)


def make_result(filename, chunk_index):
    return {
        "metadata": {
            "filename": filename,
            "chunk_index": chunk_index,
        }
    }


def test_hit_rate_at_k_returns_one_for_relevant_result():

    results = [
        make_result("other.pdf", 0),
        make_result("resume.pdf", 1),
        make_result("notes.txt", 0),
    ]

    relevant = [
        {"filename": "resume.pdf", "chunk_index": 1}
    ]

    assert hit_rate_at_k(results, relevant, k=5) == 1.0


def test_hit_rate_at_k_returns_zero_when_no_match():

    results = [
        make_result("other.pdf", 0),
        make_result("notes.txt", 1),
    ]

    relevant = [
        {"filename": "resume.pdf", "chunk_index": 1}
    ]

    assert hit_rate_at_k(results, relevant, k=5) == 0.0


def test_hit_rate_at_k_only_checks_top_k():

    results = [
        make_result("other.pdf", 0),
        make_result("other.pdf", 1),
        make_result("resume.pdf", 1),
    ]

    relevant = [
        {"filename": "resume.pdf", "chunk_index": 1}
    ]

    assert hit_rate_at_k(results, relevant, k=2) == 0.0


def test_reciprocal_rank_uses_first_relevant_position():

    results = [
        make_result("other.pdf", 0),
        make_result("other.pdf", 1),
        make_result("resume.pdf", 1),
    ]

    relevant = [
        {"filename": "resume.pdf", "chunk_index": 1}
    ]

    assert reciprocal_rank(results, relevant) == pytest.approx(1 / 3)


def test_reciprocal_rank_returns_zero_when_no_match():

    results = [
        make_result("other.pdf", 0),
        make_result("notes.txt", 1),
    ]

    relevant = [
        {"filename": "resume.pdf", "chunk_index": 1}
    ]

    assert reciprocal_rank(results, relevant) == 0.0


def test_invalid_k_raises_error():

    with pytest.raises(ValueError):
        hit_rate_at_k([], [{"filename": "resume.pdf", "chunk_index": 0}], k=0)