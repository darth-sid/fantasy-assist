"""What every ranker shares: the document and query types, and the interface that orders scored candidates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar


@dataclass
class RankDoc:
    """A document to rank: its id, searchable text, and publish time."""

    doc_id: str
    text: str
    published_at: datetime


@dataclass(frozen=True)
class Query:
    """What a query is built from; each ranker turns it into its own text from its own templates."""

    bucket: str  # "team" or "opponent", which template; "player" for the recency-only player bucket
    player: str
    team: str  # labels as they read in a query, e.g. "Cincinnati Bengals (CIN)"
    opponent: str

    def fill(self, template: str) -> str:
        return template.format(player=self.player, team=self.team, opponent=self.opponent)


class Ranker(ABC):
    """Built once over a corpus; subclasses only score candidates, and top_k() orders and caps them."""

    name: ClassVar[str]

    def __init__(self, corpus: list[RankDoc]):
        self.corpus = corpus

    @abstractmethod
    def score(self, query: Query, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        """(doc, score) for the candidates worth ranking, in any order; others are left out."""

    def top_k(self, query: Query, candidates: list[RankDoc], k: int) -> list[tuple[RankDoc, float]]:
        """The k highest-scoring candidates, best first (ties to the newer document); all of them if k < 0."""
        return best_first(self.score(query, candidates), k)


def best_first(scored: list[tuple[RankDoc, float]], k: int) -> list[tuple[RankDoc, float]]:
    """Highest score first, ties to the newer document, cut to k (all of them if k < 0)."""
    ranked = sorted(scored, key=lambda pair: (pair[1], pair[0].published_at), reverse=True)
    return ranked if k < 0 else ranked[:k]
