"""Unit tests for VectorIndex."""

import pytest

from papermind.embeddings import VectorIndex
from papermind.hybrid_search import BM25Index
from papermind.parser import TextChunk


@pytest.mark.parametrize("failure", ["empty", "encoding"])
def test_rebuild_clears_previous_document_on_failure(failure):
    class StubModel:
        fail = False

        def encode(self, texts, **_kwargs):
            if self.fail:
                raise RuntimeError("encoding failed")
            return [[1.0, 0.0] for _ in texts]

    chunk = TextChunk(
        chunk_id=0,
        text="Private source passage.",
        page_num=1,
        section_name="Results",
        char_count=23,
    )
    index = VectorIndex.__new__(VectorIndex)
    index.model = StubModel()
    index.dimension = 2
    index.build_index([chunk])

    if failure == "empty":
        index.build_index([])
    else:
        index.model.fail = True
        with pytest.raises(RuntimeError, match="encoding failed"):
            index.build_index([chunk])

    assert index.index is None
    assert index.chunks == []
    assert index.vector_to_chunk_indices == []
    assert index.lexical_index.scores("Private") == []
    assert index.search("Private") == []


def test_vector_index_build_and_search():
    index_mgr = VectorIndex()

    chunks = [
        TextChunk(
            chunk_id=0,
            text="Transformer models use self-attention mechanism.",
            page_num=1,
            section_name="Intro",
            char_count=50,
        ),
        TextChunk(
            chunk_id=1,
            text="Convolutional neural networks process images.",
            page_num=1,
            section_name="Related",
            char_count=45,
        ),
        TextChunk(
            chunk_id=2,
            text="Linear attention reduces quadratic complexity.",
            page_num=2,
            section_name="Method",
            char_count=45,
        ),
    ]

    index_mgr.build_index(chunks)
    assert index_mgr.index is not None
    assert index_mgr.index.ntotal == 3

    results = index_mgr.search("attention complexity", top_k=2)
    assert len(results) == 2
    top_chunk, score = results[0]
    assert "attention" in top_chunk.text.lower()
    assert score > 0.0


def test_vector_search_fuses_dense_and_exact_keyword_rankings():
    class StubModel:
        def encode(self, _texts, **_kwargs):
            return [[1.0, 0.0]]

    class StubFaissIndex:
        ntotal = 3

        def search(self, _query, k):
            assert k == 3
            return ([[0.95, 0.80, 0.65]], [[0, 1, 2]])

    chunks = [
        TextChunk(
            chunk_id=index,
            text=text,
            page_num=index + 1,
            section_name="Results",
            char_count=len(text),
        )
        for index, text in enumerate(
            [
                "The study demonstrates strong results.",
                "The analysis reports findings across samples.",
                "We apply XQ-17 spectrograph calibration to the detector.",
            ]
        )
    ]
    vector_index = VectorIndex.__new__(VectorIndex)
    vector_index.model = StubModel()
    vector_index.index = StubFaissIndex()
    vector_index.chunks = chunks
    vector_index.lexical_index = BM25Index([chunk.text for chunk in chunks])

    results = vector_index.search("XQ-17 spectrograph calibration", top_k=1)

    assert results[0][0].chunk_id == 2


def test_question_reference_hits_return_original_citable_chunk():
    class StubModel:
        def encode(self, _texts, **_kwargs):
            return [[1.0, 0.0]]

    class StubFaissIndex:
        ntotal = 4

        def search(self, _query, k):
            assert k == 4
            return ([[0.99, 0.95, 0.2, 0.1]], [[1, 0, 2, 3]])

    original = TextChunk(
        chunk_id=14,
        text="The proposed method combines retrieval and reranking.",
        page_num=7,
        section_name="Method",
        char_count=55,
    )
    other = TextChunk(
        chunk_id=15,
        text="The evaluation uses three datasets.",
        page_num=8,
        section_name="Experiments",
        char_count=35,
    )
    vector_index = VectorIndex.__new__(VectorIndex)
    vector_index.model = StubModel()
    vector_index.index = StubFaissIndex()
    vector_index.chunks = [original, other]
    vector_index.vector_to_chunk_indices = [0, 0, 1, 1]
    vector_index.lexical_index = BM25Index(
        [
            original.text,
            "What does the proposed method combine?",
            other.text,
            "How many datasets?",
        ]
    )

    results = vector_index.search("What does the proposed method combine?", top_k=1)

    assert len(results) == 1
    assert results[0][0] is original
    assert results[0][0].page_num == 7
    assert "What does" not in results[0][0].text
