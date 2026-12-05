import logging
from datetime import datetime, timedelta, timezone

import pytest

from ffassistant.answering.ranking import HybridRanker, Query, RankDoc, Ranker

NOW = datetime(2026, 11, 20, tzinfo=timezone.utc)
DOCS = {name: RankDoc(name, "", NOW - timedelta(days=age)) for name, age in (("a", 3), ("b", 2), ("c", 1))}
QUERY = Query(bucket="team", player="P", team="T", opponent="O")


class Fixed(Ranker):
    """Scores from a fixed table; a doc not in the table is left out, as BM25 drops zeros."""

    def __init__(self, name: str, scores: dict[str, float]):
        super().__init__(list(DOCS.values()))
        self.name = name
        self.scores = scores
        self.queries: list[Query] = []

    def score(self, query, candidates):
        self.queries.append(query)
        return [(doc, self.scores[doc.doc_id]) for doc in candidates if doc.doc_id in self.scores]


def _hybrid(*parts, rrf_k=60):
    return HybridRanker(list(DOCS.values()), list(parts), rrf_k)


def _scores(ranker):
    return {doc.doc_id: score for doc, score in ranker.top_k(QUERY, list(DOCS.values()), -1)}


def test_fusion_sums_weighted_reciprocal_ranks():
    first = (Fixed("bm25", {"a": 9.0, "b": 5.0, "c": 1.0}), 1.0)
    second = (Fixed("dense", {"a": 0.1, "b": 0.9, "c": 0.5}), 2.0)

    scores = _scores(_hybrid(first, second, rrf_k=10))

    # a: bm25 #1, dense #3; b: bm25 #2, dense #1; c: bm25 #3, dense #2
    assert scores["a"] == pytest.approx(1 / 11 + 2 / 13)
    assert scores["b"] == pytest.approx(1 / 12 + 2 / 11)
    assert scores["c"] == pytest.approx(1 / 13 + 2 / 12)


def test_every_part_gets_the_same_query_once():
    bm25, dense = Fixed("bm25", {"a": 1.0}), Fixed("dense", {"a": 1.0})

    _hybrid((bm25, 1), (dense, 1)).top_k(QUERY, list(DOCS.values()), -1)

    assert bm25.queries == dense.queries == [QUERY]


def test_top_k_logs_each_kept_items_part_ranks(caplog):
    caplog.set_level(logging.DEBUG, logger="ffassistant")
    hybrid = _hybrid((Fixed("bm25", {"a": 2.0, "b": 1.0}), 1), (Fixed("dense", {"b": 1.0}), 1))

    hybrid.top_k(QUERY, list(DOCS.values()), 1)

    # b: bm25 #2 + dense #1 beats a: bm25 #1 alone; only the kept item is logged.
    assert [r.getMessage() for r in caplog.records] == [f"hybrid team {1 / 62 + 1 / 61:.4f} [b] (bm25 #2 · dense #1)"]


def test_a_candidate_one_ranker_leaves_out_still_ranks_through_the_others():
    hybrid = _hybrid(
        (Fixed("bm25", {"a": 2.0, "b": 1.0}), 1),  # c scored 0, left out
        (Fixed("dense", {"c": 0.9, "a": 0.5, "b": 0.1}), 1),
    )

    scores = _scores(hybrid)

    assert scores["c"] == pytest.approx(1 / 61)  # nothing from bm25, no penalty
    assert hybrid.ranks(QUERY, list(DOCS.values()))["c"] == {"bm25": None, "dense": 1}


def test_candidates_no_ranker_scores_are_left_out():
    assert set(_scores(_hybrid((Fixed("bm25", {"a": 1.0}), 1)))) == {"a"}


def test_one_ranker_orders_candidates_the_same_as_it_alone():
    alone = Fixed("dense", {"a": 0.2, "b": 0.9, "c": 0.5})

    fused = _hybrid((alone, 1)).top_k(QUERY, list(DOCS.values()), -1)

    assert [d.doc_id for d, _ in fused] == [d.doc_id for d, _ in alone.top_k(QUERY, list(DOCS.values()), -1)]


def test_ties_go_to_the_newer_document():
    # a is first in one ranker and b in the other, so they tie; b is newer.
    hybrid = _hybrid(
        (Fixed("bm25", {"a": 2.0, "b": 1.0}), 1),
        (Fixed("dense", {"b": 2.0, "a": 1.0}), 1),
    )

    assert [d.doc_id for d, _ in hybrid.top_k(QUERY, [DOCS["a"], DOCS["b"]], -1)] == ["b", "a"]
