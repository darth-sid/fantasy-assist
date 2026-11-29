"""Newest-first ranking: the pre-BM25 baseline."""

from __future__ import annotations

from ffassistant.answering.ranking.base import RankDoc, Ranker, ordered


class RecencyRanker(Ranker):
    """Newest first; the score is the publish timestamp. Ignores the query and corpus."""

    def rank(self, query: str, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        return ordered([(doc, doc.published_at.timestamp()) for doc in candidates])
