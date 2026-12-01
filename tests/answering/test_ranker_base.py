from datetime import datetime, timedelta, timezone

from ffassistant.answering.ranking import RankDoc, RecencyRanker

NOW = datetime(2026, 11, 20, tzinfo=timezone.utc)


def test_top_k_keeps_the_best_k_in_rank_order():
    docs = [RankDoc(str(age), "", NOW - timedelta(days=age)) for age in (3, 0, 5, 1)]
    ranker = RecencyRanker(docs)

    assert [doc.doc_id for doc, _ in ranker.top_k("q", docs, 2)] == ["0", "1"]
    assert len(ranker.top_k("q", docs, 10)) == 4
    assert [doc.doc_id for doc, _ in ranker.top_k("q", docs, -1)] == ["0", "1", "3", "5"]
