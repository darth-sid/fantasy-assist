import logging
from datetime import datetime, timedelta, timezone

import numpy as np

from ffassistant.answering.ranking import DenseRanker, Query, RankDoc
from tests.helpers import CFG

T0 = datetime(2026, 11, 15, tzinfo=timezone.utc)
QUERY = Query(bucket="team", player="P", team="T", opponent="O")


class AxisEmbedder:
    """Embeds a query to a fixed direction so similarities are easy to read."""

    def query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0])


def _doc(doc_id: str, days_old: int = 0) -> RankDoc:
    return RankDoc(doc_id, doc_id, T0 - timedelta(days=days_old))


def test_ranks_by_cosine_similarity_to_the_query():
    docs = [_doc("near"), _doc("far"), _doc("middle")]
    vectors = {"near": np.array([3.0, 0.1]), "far": np.array([0.0, 1.0]), "middle": np.array([1.0, 1.0])}

    ranked = DenseRanker(docs, vectors, AxisEmbedder(), CFG.news).top_k(QUERY, docs, -1)

    assert [doc.doc_id for doc, _ in ranked] == ["near", "middle", "far"]
    assert abs(ranked[1][1] - 1 / np.sqrt(2)) < 1e-6


def test_candidates_without_a_vector_are_left_out_and_zero_scores_kept():
    docs = [_doc("orthogonal"), _doc("unembedded")]

    ranked = DenseRanker(docs, {"orthogonal": np.array([0.0, 1.0])}, AxisEmbedder(), CFG.news).top_k(QUERY, docs, -1)

    assert [(doc.doc_id, round(score, 6)) for doc, score in ranked] == [("orthogonal", 0.0)]


def test_ties_go_to_the_newer_document():
    docs = [_doc("old", days_old=3), _doc("new", days_old=1)]
    vectors = {"old": np.array([1.0, 0.0]), "new": np.array([2.0, 0.0])}

    ranked = DenseRanker(docs, vectors, AxisEmbedder(), CFG.news).top_k(QUERY, docs, -1)

    assert [doc.doc_id for doc, _ in ranked] == ["new", "old"]


def test_queries_with_the_dense_template_and_logs_it(caplog):
    caplog.set_level(logging.DEBUG, logger="ffassistant")
    docs = [_doc("near")]

    DenseRanker(docs, {"near": np.array([1.0, 0.0])}, AxisEmbedder(), CFG.news).top_k(QUERY, docs, -1)

    assert [r.getMessage() for r in caplog.records] == [f"dense team query: {QUERY.fill(CFG.news.query_team_dense)}"]
