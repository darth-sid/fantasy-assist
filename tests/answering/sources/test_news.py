from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import ffassistant.answering.sources.news as news_module
from ffassistant.answering.models import ResolvedContext
from ffassistant.answering.ranking import BM25Ranker
from ffassistant.answering.sources.news import news
from ffassistant.ingest.models import NewsItem, NewsTags
from ffassistant.ingest.store import NewsStore
from tests.conftest import TEAM_NAMES
from tests.fake_embedder import FakeEmbedder
from tests.helpers import CFG, with_news, with_news_dir

CUTOFF = datetime(2026, 11, 15, 18, 0, tzinfo=timezone.utc)
CTX = ResolvedContext(
    player_id="00-1",
    player_name="Terrance Ferguson",
    team="LA",
    position="TE",
    roster_status="ACT",
    season=2026,
    week=11,
    scoring_format="PPR",
)


def _item(
    doc_id: str,
    summary: str = "",
    published: datetime = CUTOFF - timedelta(days=1),
    title: str | None = None,
) -> NewsItem:
    return NewsItem(
        doc_id=doc_id,
        url=f"https://example.com/{doc_id}",
        source="rotowire",
        title=title or f"Title {doc_id}",
        summary=summary,
        published_at=published.isoformat(timespec="seconds"),
        fetched_at=published.isoformat(timespec="seconds"),
        raw={},
    )


def _tags(doc_id: str, player_ids: list[str] = (), teams: list[str] = ()) -> NewsTags:
    return NewsTags(doc_id=doc_id, player_ids=list(player_ids), teams=list(teams))


_NEWS_DIR: Path


@pytest.fixture(autouse=True)
def _news_dir(tmp_path):
    global _NEWS_DIR
    _NEWS_DIR = tmp_path / "news"


def _store(items: list[NewsItem], tags: list[NewsTags]) -> None:
    with NewsStore(_NEWS_DIR) as store:
        store.add_items(items)
        store.set_tags(tags)


def _run(items: list[NewsItem], tags: list[NewsTags], ranker: str = "recency", **news_overrides):
    _store(items, tags)
    cfg = with_news(with_news_dir(_NEWS_DIR), ranker=ranker, **news_overrides)
    return news(CTX, "ARI", CUTOFF, cfg)


def _buckets(result) -> dict[str, list[str]]:
    if result.status == "empty":
        return {}
    assert result.status == "ok"
    return {
        name: [entry.doc_id for entry in getattr(result.data, name)]
        for name in ("player", "team", "opponent")
    }


def test_each_bucket(monkeypatch):
    items = [_item("p"), _item("t"), _item("o"), _item("other")]
    tags = [
        _tags("p", player_ids=["00-1"], teams=["LA"]),
        _tags("t", player_ids=["00-2"], teams=["LA"]),
        _tags("o", teams=["ARI"]),
        _tags("other", teams=["KC"]),
    ]

    assert _buckets(_run(items, tags)) == {
        "player": ["p"],
        "team": ["t"],
        "opponent": ["o"],
    }


def test_item_lands_in_first_qualifying_bucket(monkeypatch):
    items = [_item("player-and-opp"), _item("team-and-opp")]
    tags = [
        _tags("player-and-opp", player_ids=["00-1"], teams=["LA", "ARI"]),
        _tags("team-and-opp", teams=["ARI", "LA"]),
    ]

    assert _buckets(_run(items, tags)) == {
        "player": ["player-and-opp"],
        "team": ["team-and-opp"],
        "opponent": [],
    }


def test_per_bucket_caps_and_newest_first(monkeypatch):
    days = [3, 1, 6, 2, 5, 4]
    items = [
        _item(f"{kind}-{d}", published=CUTOFF - timedelta(days=d))
        for kind in ("p", "t", "o")
        for d in days
    ]
    tags = [_tags(f"p-{d}", player_ids=["00-1"]) for d in days]
    tags += [_tags(f"t-{d}", teams=["LA"]) for d in days]
    tags += [_tags(f"o-{d}", teams=["ARI"]) for d in days]

    assert _buckets(_run(items, tags)) == {
        "player": ["p-1", "p-2", "p-3", "p-4", "p-5"],
        "team": ["t-1", "t-2", "t-3"],
        "opponent": ["o-1", "o-2", "o-3"],
    }


def test_untagged_items_are_skipped(monkeypatch):
    result = _run([_item("untagged")], [])

    assert result.status == "empty"


def test_lookback_window_bounds(monkeypatch):
    items = [
        _item("at-start", published=CUTOFF - timedelta(days=14)),
        _item("before-start", published=CUTOFF - timedelta(days=14, seconds=1)),
        _item("just-before-cutoff", published=CUTOFF - timedelta(seconds=1)),
        _item("at-cutoff", published=CUTOFF),
    ]
    tags = [_tags(item.doc_id, player_ids=["00-1"]) for item in items]

    assert _buckets(_run(items, tags))["player"] == ["just-before-cutoff", "at-start"]


def test_strips_rotowire_boilerplate_and_truncates(monkeypatch):
    items = [
        _item("short", "Ruled out. Visit RotoWire.com for more analysis on this update."),
        _item("long", "x" * 600, published=CUTOFF - timedelta(days=2)),
    ]
    tags = [_tags("short", player_ids=["00-1"]), _tags("long", player_ids=["00-1"])]

    result = _run(items, tags)

    assert [entry.summary for entry in result.data.player] == ["Ruled out.", "x" * 500 + "..."]


def test_ok_carries_cutoff_and_entry_fields(monkeypatch):
    result = _run([_item("a", "Ruled out.")], [_tags("a", player_ids=["00-1"])])

    assert result.data.cutoff == "2026-11-15T18:00:00+00:00"
    entry = result.data.player[0]
    assert (entry.source, entry.title, entry.url, entry.published_at) == (
        "rotowire",
        "Title a",
        "https://example.com/a",
        "2026-11-14T18:00:00+00:00",
    )


def test_missing_files_are_empty(tmp_path):
    result = news(CTX, "ARI", CUTOFF, with_news_dir(tmp_path / "missing"))

    assert result.status == "empty"
    assert result.source == "news"


def test_error_status_when_read_raises(monkeypatch):
    def _raise(news_dir):
        raise OSError("disk gone")

    monkeypatch.setattr(news_module, "NewsStore", _raise)

    result = news(CTX, "ARI", CUTOFF, CFG)

    assert result.status == "error"
    assert result.data is None
    assert "disk gone" in result.error


def _bm25(items: list[NewsItem], tags: list[NewsTags], **news_overrides):
    news_overrides.setdefault("query_team", "cornerback injury")
    return _run(items, tags, ranker="bm25", **news_overrides)


def _team_ids(result) -> list[str]:
    return [entry.doc_id for entry in result.data.team]


def test_recency_ranker_scores_are_timestamps(monkeypatch):
    result = _run([_item("t")], [_tags("t", teams=["LA"])])

    assert result.data.team[0].score == (CUTOFF - timedelta(days=1)).timestamp()


def test_bm25_orders_relevant_item_above_irrelevant(monkeypatch):
    items = [
        _item("uniforms", title="Rams unveil throwback uniforms", published=CUTOFF - timedelta(hours=1)),
        _item("cb", title="Rams cornerback ruled out with injury", published=CUTOFF - timedelta(days=3)),
        _item("ticket", title="Rams ticket injury waiver", published=CUTOFF - timedelta(days=2)),
    ]
    tags = [_tags(i.doc_id, teams=["LA"]) for i in items]

    assert _team_ids(_bm25(items, tags, team_top_k=1)) == ["cb"]


def test_bm25_drops_zero_score_items(monkeypatch):
    items = [
        _item("cb", title="Rams cornerback ruled out"),
        _item("uniforms", title="Rams unveil throwback uniforms"),
    ]
    tags = [_tags(i.doc_id, teams=["LA"]) for i in items]

    assert _team_ids(_bm25(items, tags)) == ["cb"]


def test_bm25_ties_go_to_the_newer_item(monkeypatch):
    items = [
        _item("old", title="Rams cornerback hurt", published=CUTOFF - timedelta(days=3)),
        _item("new", title="Rams cornerback hurt", published=CUTOFF - timedelta(days=1)),
    ]
    tags = [_tags(i.doc_id, teams=["LA"]) for i in items]

    assert _team_ids(_bm25(items, tags, team_top_k=1)) == ["new"]


def test_bm25_term_weights_come_from_the_whole_window(monkeypatch):
    items = [
        _item("cb", title="Rams cornerback injury update"),
        _item("other", title="Rams practice notes"),
    ]
    tags = [_tags(i.doc_id, teams=["LA"]) for i in items]
    alone = _bm25(items, tags, query_team="injury").data.team[0].score

    # An item outside the bucket (a KC item) that also says "injury" lowers that term's weight.
    outside = _item("kc", title="Chiefs injury report")
    with_outside = _bm25(
        [*items, outside], [*tags, _tags("kc", teams=["KC"])], query_team="injury"
    )

    assert _team_ids(with_outside) == ["cb"]
    assert with_outside.data.team[0].score < alone


def test_player_bucket_ignores_ranker(monkeypatch):
    items = [
        _item("p-irrelevant", title="Ferguson unveils new cleats", published=CUTOFF - timedelta(days=1)),
        _item("p-injury", title="Ferguson cornerback injury", published=CUTOFF - timedelta(days=2)),
    ]
    tags = [_tags(i.doc_id, player_ids=["00-1"]) for i in items]

    result = _bm25(items, tags)

    assert [entry.doc_id for entry in result.data.player] == ["p-irrelevant", "p-injury"]
    # Ranked by RecencyRanker, so the score is the publish timestamp.
    assert [entry.score for entry in result.data.player] == [
        (CUTOFF - timedelta(days=days)).timestamp() for days in (1, 2)
    ]


def test_selected_items_render_newest_first(monkeypatch):
    items = [
        _item("strong-old", title="Rams cornerback injury cornerback", published=CUTOFF - timedelta(days=5)),
        _item("weak-new", title="Rams cornerback signs", published=CUTOFF - timedelta(days=1)),
    ]
    tags = [_tags(i.doc_id, teams=["LA"]) for i in items]

    result = _bm25(items, tags)

    assert _team_ids(result) == ["weak-new", "strong-old"]
    assert result.data.team[1].score > result.data.team[0].score


def test_news_query_fills_placeholders():
    query = news_module.news_query(CTX, "ARI", "team", CFG.news, TEAM_NAMES)

    assert query.startswith("quarterback passing receiver")


def test_teams_expand_to_full_name_and_abbreviation():
    query = news_module.news_query(CTX, "ARI", "opponent", CFG.news, TEAM_NAMES)

    assert query.startswith("Arizona Cardinals (ARI) defense")
    # An abbreviation with no known name is left as is.
    assert news_module.news_query(CTX, "XYZ", "opponent", CFG.news, TEAM_NAMES).startswith("XYZ defense")


def test_bm25_matches_stemmed_forms(monkeypatch):
    items = [_item("plural", title="Rams battling injuries")]

    result = _bm25(items, [_tags("plural", teams=["LA"])], query_team="injury")

    assert _team_ids(result) == ["plural"]


def test_bm25_index_is_built_once_per_call(monkeypatch):
    built = []

    class CountingBM25(BM25Ranker):
        def __init__(self, corpus):
            built.append(corpus)
            super().__init__(corpus)

    monkeypatch.setattr(news_module, "BM25Ranker", CountingBM25)
    items = [_item("t", title="Rams cornerback injury"), _item("o", title="Cardinals injury")]
    tags = [_tags("t", teams=["LA"]), _tags("o", teams=["ARI"])]

    result = _bm25(items, tags)

    assert len(built) == 1
    assert (_team_ids(result), [e.doc_id for e in result.data.opponent]) == (["t"], ["o"])


def test_fetched_before_freezes_the_corpus(monkeypatch):
    published = CUTOFF - timedelta(days=2)
    early = _item("early", published=published)
    late = _item("late", published=published).model_copy(
        update={"fetched_at": (CUTOFF - timedelta(hours=1)).isoformat(timespec="seconds")}
    )
    _store([early, late], [_tags("early", player_ids=["00-1"]), _tags("late", player_ids=["00-1"])])
    cfg = with_news_dir(_NEWS_DIR)

    frozen = news(CTX, "ARI", CUTOFF, cfg, fetched_before=CUTOFF - timedelta(days=1))
    unfrozen = news(CTX, "ARI", CUTOFF, cfg)

    assert [e.doc_id for e in frozen.data.player] == ["early"]
    assert {e.doc_id for e in unfrozen.data.player} == {"early", "late"}


def test_unknown_ranker_is_a_news_error():
    result = _run([_item("t")], [_tags("t", teams=["LA"])], ranker="nope")

    assert result.status == "error"
    assert "unknown news ranker: 'nope'" in result.error


def _embedded(items: list[NewsItem], tags: list[NewsTags]) -> None:
    from ffassistant.ingest.index import embedding_text

    _store(items, tags)
    with NewsStore(_NEWS_DIR) as store:
        by_id = {t.doc_id: t for t in tags}
        vectors = FakeEmbedder().documents([embedding_text(i, by_id.get(i.doc_id)) for i in items])
        store.set_vectors(CFG.news.embedding_model, {i.doc_id: v for i, v in zip(items, vectors)})


def test_dense_ranker_ranks_team_news_by_similarity_to_the_dense_query():
    items = [
        _item("cb", title="Rams cornerback injury update"),
        _item("uniforms", title="Rams unveil throwback uniforms"),
    ]
    tags = [_tags(i.doc_id, teams=["LA"]) for i in items]
    _embedded(items, tags)

    result = news(
        CTX, "ARI", CUTOFF,
        with_news(with_news_dir(_NEWS_DIR), ranker="dense", query_team_dense="cornerback injury", team_top_k=1),
    )

    assert _team_ids(result) == ["cb"]
    assert result.data.team[0].score > 0


def test_dense_ranker_leaves_out_items_not_embedded_yet():
    _store([_item("t")], [_tags("t", teams=["LA"])])

    result = news(CTX, "ARI", CUTOFF, with_news(with_news_dir(_NEWS_DIR), ranker="dense"))

    assert result.status == "ok" and result.data.team == []


def test_dense_ranker_uses_the_dense_query_templates():
    dense = with_news(ranker="dense").news

    team = news_module.news_query(CTX, "ARI", "team", dense, TEAM_NAMES)
    opponent = news_module.news_query(CTX, "ARI", "opponent", dense, TEAM_NAMES)
    assert "a Los Angeles Rams (LA) offensive player who affects Terrance Ferguson:" in team
    assert "Arizona Cardinals (ARI) defensive player" in opponent


def _defender_and_receiver():
    # Same RotoWire-style wording; only the tagged players' positions tell them apart.
    items = [
        _item("wr", title="Smith: Limited at practice", published=CUTOFF - timedelta(days=1)),
        _item("cb", title="Jones: Limited at practice", published=CUTOFF - timedelta(days=2)),
    ]
    tags = [
        NewsTags(doc_id="wr", player_ids=["p-wr"], teams=["ARI"], positions=["WR"]),
        NewsTags(doc_id="cb", player_ids=["p-cb"], teams=["ARI"], positions=["DB"]),
    ]
    return items, tags


def test_bm25_ranks_on_the_tagged_players_positions():
    items, tags = _defender_and_receiver()

    result = _run(items, tags, ranker="bm25", query_opponent="{opponent} defense cornerback", opponent_top_k=1)

    # Same wording; only the cornerback's position terms match, so it beats the newer receiver item.
    assert [e.doc_id for e in result.data.opponent] == ["cb"]
