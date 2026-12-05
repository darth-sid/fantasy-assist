from datetime import datetime, timedelta, timezone

from ffassistant.answering.ranking import Query, RankDoc, RecencyRanker

NOW = datetime(2026, 11, 20, tzinfo=timezone.utc)
QUERY = Query(bucket="team", player="P", team="T", opponent="O")


def test_top_k_keeps_the_best_k_in_rank_order():
    docs = [RankDoc(str(age), "", NOW - timedelta(days=age)) for age in (3, 0, 5, 1)]
    ranker = RecencyRanker(docs)

    assert [doc.doc_id for doc, _ in ranker.top_k(QUERY, docs, 2)] == ["0", "1"]
    assert len(ranker.top_k(QUERY, docs, 10)) == 4
    assert [doc.doc_id for doc, _ in ranker.top_k(QUERY, docs, -1)] == ["0", "1", "3", "5"]


def test_query_fills_its_fields_into_a_template():
    query = Query(bucket="team", player="Joe Burrow", team="Cincinnati Bengals (CIN)", opponent="X")

    assert query.fill("{player} of the {team} vs {opponent}") == "Joe Burrow of the Cincinnati Bengals (CIN) vs X"
