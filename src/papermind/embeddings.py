"""Vector embedding and FAISS index manager for PaperMind AI.

Generates dense vector embeddings using sentence-transformers and builds similarity search indices.
"""

from collections import Counter

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from papermind.config import config
from papermind.hybrid_search import BM25Index, reciprocal_rank_fusion
from papermind.parser import TextChunk
from papermind.utils.logger import logger


class VectorIndex:
    """Manages dense vector generation and FAISS similarity indexing."""

    def __init__(self, model_name: str = config.embedding_model_name):
        self.model_name = model_name
        logger.info(f"Initializing embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[TextChunk] = []
        self.vector_to_chunk_indices: list[int] = []
        self.lexical_index = BM25Index([])

    def build_index(
        self,
        chunks: list[TextChunk],
        question_references: list[list[str]] | None = None,
    ) -> None:
        """Index source passages and optional generated question aliases."""
        # A failed or empty rebuild must not expose passages from the previous document.
        self.index = None
        self.chunks = []
        self.vector_to_chunk_indices = []
        self.lexical_index = BM25Index([])
        if not chunks:
            logger.warning("Empty chunk list provided for indexing.")
            return
        if question_references is not None and len(question_references) != len(chunks):
            raise ValueError(
                "Question references must contain one list per source chunk."
            )

        vector_to_chunk_indices = []
        texts = []
        for chunk_index, chunk in enumerate(chunks):
            texts.append(chunk.text)
            vector_to_chunk_indices.append(chunk_index)
            if question_references is not None:
                for reference in question_references[chunk_index]:
                    if isinstance(reference, str) and reference.strip():
                        texts.append(reference.strip())
                        vector_to_chunk_indices.append(chunk_index)
        lexical_index = BM25Index(texts)

        logger.info(f"Generating embeddings for {len(texts)} document chunks...")
        embeddings = self.model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        )
        embeddings_np = np.array(embeddings, dtype=np.float32)

        # Inner Product on normalized vectors equals Cosine Similarity
        index = faiss.IndexFlatIP(self.dimension)
        index.add(embeddings_np)
        self.index = index
        self.chunks = chunks
        self.vector_to_chunk_indices = vector_to_chunk_indices
        self.lexical_index = lexical_index

        logger.info(
            f"Successfully built FAISS index with {self.index.ntotal} vectors (dim={self.dimension})"
        )

    def search(self, query: str, top_k: int = 4) -> list[tuple[TextChunk, float]]:
        """Perform semantic search for query and return top_k matching chunks with similarity scores."""
        if self.index is None or self.index.ntotal == 0:
            logger.error(
                "FAISS index is uninitialized or empty. Call build_index first."
            )
            return []

        query_vec = self.model.encode([query], normalize_embeddings=True)
        query_vec_np = np.array(query_vec, dtype=np.float32)

        vector_to_chunk = getattr(
            self, "vector_to_chunk_indices", list(range(len(self.chunks)))
        )
        max_vectors_per_chunk = max(Counter(vector_to_chunk).values(), default=1)
        candidate_count = min(
            max(top_k * max_vectors_per_chunk * 4, top_k), self.index.ntotal
        )
        dense_scores, dense_indices = self.index.search(query_vec_np, k=candidate_count)
        dense_ranking = list(
            dict.fromkeys(
                vector_to_chunk[int(idx)]
                for idx in dense_indices[0]
                if 0 <= idx < len(vector_to_chunk)
            )
        )
        lexical_scores = self.lexical_index.scores(query)
        lexical_ranking = sorted(
            (idx for idx, score in enumerate(lexical_scores) if score > 0),
            key=lambda idx: (-lexical_scores[idx], idx),
        )[:candidate_count]
        lexical_ranking = list(
            dict.fromkeys(
                vector_to_chunk[idx]
                for idx in lexical_ranking
                if idx < len(vector_to_chunk)
            )
        )
        fused_ranking = reciprocal_rank_fusion(dense_ranking, lexical_ranking)
        dense_score_by_index: dict[int, float] = {}
        for idx, score in zip(dense_indices[0], dense_scores[0]):
            if 0 <= idx < len(vector_to_chunk):
                chunk_index = vector_to_chunk[int(idx)]
                dense_score_by_index[chunk_index] = max(
                    dense_score_by_index.get(chunk_index, float("-inf")), float(score)
                )

        return [
            (self.chunks[idx], dense_score_by_index.get(idx, 0.0))
            for idx in fused_ranking[:top_k]
        ]
