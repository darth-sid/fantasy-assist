"""Dense ranking: cosine similarity between a query embedding and stored item embeddings."""

from __future__ import annotations

import logging

import numpy as np

from ffassistant.answering.ranking.base import Query, RankDoc, Ranker
from ffassistant.clients.embedding_client import Embedder
from ffassistant.config import NewsConfig

_log = logging.getLogger(__name__)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


class DenseRanker(Ranker):
    """Cosine similarity to the query; candidates without a stored vector are left out.
    Queries with the sentence templates (news.query_team_dense / query_opponent_dense)."""

    name = "dense"

    def __init__(
        self, corpus: list[RankDoc], vectors: dict[str, np.ndarray], embedder: Embedder, cfg: NewsConfig
    ):
        super().__init__(corpus)
        self._vectors = {doc_id: _unit(v) for doc_id, v in vectors.items()}
        self._embedder = embedder
        self._templates = {"team": cfg.query_team_dense, "opponent": cfg.query_opponent_dense}

    def _text(self, query: Query) -> str:
        text = query.fill(self._templates[query.bucket])
        _log.debug("%s %s query: %s", self.name, query.bucket, text)
        return text

    def score(self, query: Query, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        embedded = [doc for doc in candidates if doc.doc_id in self._vectors]
        if not embedded:
            return []
        query_vector = _unit(self._embedder.query(self._text(query)))
        return [(doc, float(self._vectors[doc.doc_id] @ query_vector)) for doc in embedded]
