"""What every ranker shares: the document type, and the interface that orders scored candidates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


@dataclass
class RankDoc:
    """A document to rank: its id, searchable text, and publish time."""

    doc_id: str
    text: str
    published_at: datetime


class Ranker(ABC):
    """Built once over a corpus; subclasses only score candidates, and top_k() orders and caps them."""

    def __init__(self, corpus: list[RankDoc]):
        self.corpus = corpus

    @abstractmethod
    def score(self, query: str, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        """(doc, score) for the candidates worth ranking, in any order; others are left out."""

    def top_k(self, query: str, candidates: list[RankDoc], k: int) -> list[tuple[RankDoc, float]]:
        """The k highest-scoring candidates, best first (ties to the newer document); all of them if k < 0."""
        scored = self.score(query, candidates)
        ranked = sorted(scored, key=lambda pair: (pair[1], pair[0].published_at), reverse=True)
        return ranked if k < 0 else ranked[:k]
