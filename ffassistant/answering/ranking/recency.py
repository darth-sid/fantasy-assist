"""Newest-first ranking: the pre-BM25 baseline."""

from __future__ import annotations

from ffassistant.answering.ranking.base import Query, RankDoc, Ranker


class RecencyRanker(Ranker):
    """Newest first; the score is the publish timestamp. Ignores the query and corpus."""

    name = "recency"

    def score(self, query: Query, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        return [(doc, doc.published_at.timestamp()) for doc in candidates]
