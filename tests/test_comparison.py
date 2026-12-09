"""Tests for balanced cross-paper retrieval and citation metadata."""

import pytest

from papermind.comparison import PaperComparison
from papermind.parser import TextChunk


def make_chunk(chunk_id, text, title=None):
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        page_num=chunk_id + 1,
        section_name="Results",
        char_count=len(text),
        source_title=title,
    )


class StubIndex:
    def __init__(self, matches):
        self.matches = matches
        self.chunks = [chunk for chunk, _score in matches]

    def search(self, _query, top_k):
        return self.matches[:top_k]


def test_comparison_balances_evidence_and_keeps_paper_citations():
    paper_a = [make_chunk(0, "Paper A reports a 20 percent improvement.")]
    paper_b = [make_chunk(0, "Paper B reports a 15 percent improvement.")]
    ranked = [
        (make_chunk(i, f"Paper A evidence passage {i}", "Paper A"), 0.99 - i / 100)
        for i in range(3)
    ] + [
        (make_chunk(i, f"Paper B evidence passage {i}", "Paper B"), 0.89 - i / 100)
        for i in range(3)
    ]
    comparison = PaperComparison(
        [("Paper A", paper_a), ("Paper B", paper_b)],
        llm_provider="offline",
        vector_index=StubIndex(ranked),
    )

    response = comparison.compare("How do their reported improvements differ?")

    assert response.query == "How do their reported improvements differ?"
    assert [source.source_title for source in response.sources] == [
        "Paper A",
        "Paper B",
        "Paper A",
        "Paper B",
        "Paper A",
        "Paper B",
    ]
    assert "[S1]" in response.answer
    assert "[S2]" in response.answer
    assert "Paper A evidence passage" in response.answer


def test_comparison_requires_distinct_readable_papers():
    chunks = [make_chunk(0, "Evidence")]

    with pytest.raises(ValueError, match="at least two"):
        PaperComparison([("Only paper", chunks)], vector_index=StubIndex([]))
    with pytest.raises(ValueError, match="unique"):
        PaperComparison(
            [("Same title", chunks), (" same title ", chunks)],
            vector_index=StubIndex([]),
        )
    with pytest.raises(ValueError, match="no readable text"):
        PaperComparison(
            [("Paper A", chunks), ("Paper B", [])], vector_index=StubIndex([])
        )


def test_comparison_rejects_empty_question_and_invalid_passage_count():
    chunks = [make_chunk(0, "Evidence")]
    comparison = PaperComparison(
        [("Paper A", chunks), ("Paper B", chunks)],
        llm_provider="offline",
        vector_index=StubIndex([]),
    )

    with pytest.raises(ValueError, match="question"):
        comparison.compare("  ")
    with pytest.raises(ValueError, match="positive integer"):
        comparison.compare("question", passages_per_paper=0)
