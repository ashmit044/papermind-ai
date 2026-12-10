"""Lightweight lexical retrieval and rank fusion for academic paper chunks."""

import math
import re
from collections import Counter


class BM25Index:
    """A small in-memory BM25 index for exact terminology and acronym matches."""

    TOKEN_PATTERN = re.compile(r"(?u)\b\w+\b")

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and b between 0 and 1.")
        self.k1 = k1
        self.b = b
        self.tokens = [self.tokenize(document) for document in documents]
        self.lengths = [len(document) for document in self.tokens]
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0
        )
        self.term_frequencies = [Counter(document) for document in self.tokens]
        document_frequency = Counter(
            term for frequencies in self.term_frequencies for term in frequencies
        )
        self.idf = {
            term: math.log(1 + (len(self.tokens) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """Normalize words while preserving technical tokens such as C++ as C."""
        return cls.TOKEN_PATTERN.findall(text.lower())

    def scores(self, query: str) -> list[float]:
        """Return BM25 scores in the same order as indexed documents."""
        query_terms = set(self.tokenize(query))
        if not query_terms or not self.tokens:
            return [0.0] * len(self.tokens)

        scores = []
        for frequencies, document_length in zip(self.term_frequencies, self.lengths):
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                length_norm = (
                    1 - self.b + self.b * document_length / max(self.average_length, 1)
                )
                score += (
                    self.idf[term]
                    * frequency
                    * (self.k1 + 1)
                    / (frequency + self.k1 * length_norm)
                )
            scores.append(score)
        return scores


def reciprocal_rank_fusion(*ranked_lists: list[int], constant: int = 60) -> list[int]:
    """Merge ranked document positions without comparing unlike score scales."""
    if constant < 0:
        raise ValueError("RRF constant must be non-negative.")
    fused_scores: dict[int, float] = {}
    for ranked_list in ranked_lists:
        for rank, document_id in enumerate(ranked_list, start=1):
            fused_scores[document_id] = fused_scores.get(document_id, 0.0) + 1 / (
                constant + rank
            )
    return sorted(
        fused_scores,
        key=lambda document_id: (-fused_scores[document_id], document_id),
    )
