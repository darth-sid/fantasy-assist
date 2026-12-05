"""Reciprocal rank fusion of other rankers: ranks, not raw scores, so no scale needs matching."""

from __future__ import annotations

import logging

from ffassistant.answering.ranking.base import Query, RankDoc, Ranker, best_first

_log = logging.getLogger(__name__)


class HybridRanker(Ranker):
    """Fuses (ranker, weight) parts: score(d) = sum of weight / (rrf_k + rank(d)), rank 1-based among
    the candidates that part scored; a part that leaves a candidate out adds nothing for it."""

    name = "hybrid"

    def __init__(self, corpus: list[RankDoc], parts: list[tuple[Ranker, float]], rrf_k: int):
        super().__init__(corpus)
        self.parts = parts
        self.rrf_k = rrf_k

    def ranks(self, query: Query, candidates: list[RankDoc]) -> dict[str, dict[str, int | None]]:
        """doc_id -> part name -> its 1-based rank among the candidates that part scored (None if it
        left the candidate out)."""
        ranks = {doc.doc_id: {part.name: None for part, _ in self.parts} for doc in candidates}
        for part, _ in self.parts:
            for rank, (doc, _) in enumerate(part.top_k(query, candidates, -1), 1):
                ranks[doc.doc_id][part.name] = rank
        return ranks

    def _fuse(
        self, ranks: dict[str, dict[str, int | None]], candidates: list[RankDoc]
    ) -> list[tuple[RankDoc, float]]:
        weights = {part.name: weight for part, weight in self.parts}
        scored = []
        for doc in candidates:
            found = {name: rank for name, rank in ranks[doc.doc_id].items() if rank is not None}
            if found:
                scored.append((doc, sum(weights[name] / (self.rrf_k + rank) for name, rank in found.items())))
        return scored

    def score(self, query: Query, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        return self._fuse(self.ranks(query, candidates), candidates)

    def top_k(self, query: Query, candidates: list[RankDoc], k: int) -> list[tuple[RankDoc, float]]:
        # Ranks each part once, then logs what each kept item's fused score is made of.
        ranks = self.ranks(query, candidates)
        ranked = best_first(self._fuse(ranks, candidates), k)
        for doc, score in ranked:
            parts = " · ".join(
                f"{name} #{rank}" if rank is not None else f"{name} -" for name, rank in ranks[doc.doc_id].items()
            )
            label = f"[{doc.doc_id}] {doc.text[:60]}".rstrip()
            _log.debug("hybrid %s %.4f %s (%s)", query.bucket, score, label, parts)
        return ranked
