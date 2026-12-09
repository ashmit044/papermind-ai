"""Tests for lexical matching and hybrid retrieval ranking."""

import pytest

from papermind.hybrid_search import BM25Index, reciprocal_rank_fusion


def test_bm25_prefers_exact_technical_terms():
    index = BM25Index(
        [
            "The method improves model quality.",
            "We evaluate TF-IDF with BM25 retrieval on scientific abstracts.",
            "The model improves the results on datasets.",
        ]
    )

    scores = index.scores("BM25 TF-IDF retrieval")

    assert scores[1] > scores[0]
    assert scores[1] > scores[2]
    assert scores[0] == 0


def test_bm25_handles_empty_query_and_empty_corpus():
    assert BM25Index(["some text"]).scores("   ") == [0.0]
    assert BM25Index([]).scores("query") == []


def test_reciprocal_rank_fusion_rewards_agreement_and_breaks_ties_stably():
    assert reciprocal_rank_fusion([2, 1, 3], [1, 2, 4]) == [1, 2, 3, 4]


@pytest.mark.parametrize("k1,b", [(0, 0.75), (1.5, -0.1), (1.5, 1.1)])
def test_bm25_rejects_invalid_parameters(k1, b):
    with pytest.raises(ValueError, match="BM25"):
        BM25Index(["text"], k1=k1, b=b)


def test_rrf_rejects_negative_constant():
    with pytest.raises(ValueError, match="RRF"):
        reciprocal_rank_fusion([0], constant=-1)
