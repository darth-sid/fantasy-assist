"""Dense ranking: cosine similarity between a query embedding and stored item embeddings."""

from __future__ import annotations

import numpy as np

from ffassistant.answering.ranking.base import RankDoc, Ranker, ordered
from ffassistant.clients.embedding_client import Embedder


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


class DenseRanker(Ranker):
    """Cosine similarity to the query; candidates without a stored vector are left out."""

    def __init__(self, corpus: list[RankDoc], vectors: dict[str, np.ndarray], embedder: Embedder):
        super().__init__(corpus)
        self._vectors = {doc_id: _unit(v) for doc_id, v in vectors.items()}
        self._embedder = embedder

    def rank(self, query: str, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        embedded = [doc for doc in candidates if doc.doc_id in self._vectors]
        if not embedded:
            return []
        query_vector = _unit(self._embedder.query(query))
        return ordered([(doc, float(self._vectors[doc.doc_id] @ query_vector)) for doc in embedded])
