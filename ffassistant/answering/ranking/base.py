"""What every ranker shares: the document type, the interface, and score ordering."""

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
    """Built once over a corpus; rank() orders candidates for a query as (doc, score) pairs."""

    def __init__(self, corpus: list[RankDoc]):
        self.corpus = corpus

    @abstractmethod
    def rank(self, query: str, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]: ...


def ordered(scored: list[tuple[RankDoc, float]]) -> list[tuple[RankDoc, float]]:
    """Highest score first; ties go to the newer document."""
    return sorted(scored, key=lambda pair: (pair[1], pair[0].published_at), reverse=True)
