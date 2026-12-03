from datetime import datetime, timedelta, timezone

import pytest

from ffassistant.ingest.models import NewsItem, NewsTags
from ffassistant.ingest.store import DB_FILE, NewsStore

T0 = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)


def _item(doc_id: str, hours: int = 0, fetched_hours: int | None = None) -> NewsItem:
    published = (T0 + timedelta(hours=hours)).isoformat(timespec="seconds")
    fetched = (T0 + timedelta(hours=hours if fetched_hours is None else fetched_hours)).isoformat(timespec="seconds")
    return NewsItem(
        doc_id=doc_id, url=f"https://x/{doc_id}", source="s", title=f"t {doc_id}", summary="s",
        published_at=published, fetched_at=fetched,
        raw={"title": "t", "summary": None, "link": f"https://x/{doc_id}", "published": None},
    )


def _tags(doc_id: str, players=(), teams=()) -> NewsTags:
    return NewsTags(doc_id=doc_id, player_ids=list(players), teams=list(teams))


@pytest.fixture
def store(tmp_path):
    with NewsStore(tmp_path / "news") as s:
        yield s


def test_creates_the_database_on_first_use(tmp_path):
    NewsStore(tmp_path / "news").close()

    assert (tmp_path / "news" / DB_FILE).exists()


def test_add_items_round_trips_and_counts_only_new(store):
    assert store.add_items([_item("a"), _item("b"), _item("a")]) == 2
    assert store.add_items([_item("b"), _item("c", 1)]) == 1

    assert store.items(doc_ids=["a"]) == [_item("a")]
    assert [i.doc_id for i in store.items()] == ["c", "a", "b"]  # newest first, ties in insert order


def test_time_filters_are_half_open_and_compose(store):
    store.add_items([_item("old", -48), _item("edge", 0), _item("new", 5), _item("late", 6, fetched_hours=30)])

    window = store.items(published_from=T0, published_before=T0 + timedelta(hours=6))
    assert [i.doc_id for i in window] == ["new", "edge"]
    # A bound with sub-second precision still orders correctly against stored second-precision times.
    assert [i.doc_id for i in store.items(published_before=T0 + timedelta(microseconds=1))] == ["edge", "old"]
    assert "late" not in {i.doc_id for i in store.items(fetched_before=T0 + timedelta(hours=10))}


def test_tags_filter_items_by_player_team_and_tagged(store):
    store.add_items([_item("a"), _item("b", 1), _item("c", 2)])
    store.set_tags([_tags("a", players=["00-1"], teams=["CIN"]), _tags("b", teams=["PIT"]), ])

    assert [i.doc_id for i in store.items(player="00-1")] == ["a"]
    assert [i.doc_id for i in store.items(team="PIT")] == ["b"]
    assert [i.doc_id for i in store.items(tagged=False)] == ["c"]
    assert [i.doc_id for i in store.items(tagged=True, team="CIN")] == ["a"]


def test_an_item_with_no_mentions_is_still_tagged(store):
    store.add_items([_item("quiet")])
    store.set_tags([_tags("quiet")])

    assert store.items(tagged=False) == []
    assert store.tags() == [_tags("quiet")]


def test_set_tags_replaces_an_items_tags(store):
    store.add_items([_item("a")])
    store.set_tags([_tags("a", teams=["OLD"])])
    store.set_tags([_tags("a", players=["00-2", "00-1"], teams=["KC"])])

    assert store.tags(["a"]) == [_tags("a", players=["00-1", "00-2"], teams=["KC"])]


def test_replace_tags_clears_everything_else(store):
    store.add_items([_item("a"), _item("b", 1)])
    store.set_tags([_tags("a", teams=["BUF"]), _tags("b", teams=["MIA"])])

    store.replace_tags([_tags("a", teams=["KC"])])

    assert store.tags() == [_tags("a", teams=["KC"])]
    assert [i.doc_id for i in store.items(tagged=False)] == ["b"]


def test_failed_replace_keeps_the_old_tags(store):
    store.add_items([_item("a")])
    store.set_tags([_tags("a", teams=["BUF"])])

    def broken():
        yield _tags("a", teams=["KC"])
        raise RuntimeError("tagger crashed")

    with pytest.raises(RuntimeError):
        store.replace_tags(broken())

    assert store.tags() == [_tags("a", teams=["BUF"])]


def test_vectors_round_trip_per_model(store):
    import numpy as np

    store.add_items([_item("a"), _item("b", 1)])
    store.set_vectors("m1", {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])})
    store.set_vectors("m2", {"a": np.array([0.5, 0.5])})

    assert set(store.vectors("m1", ["a", "b", "missing"])) == {"a", "b"}
    assert store.vectors("m2", ["a"])["a"].tolist() == [0.5, 0.5]
    assert [i.doc_id for i in store.items(unembedded="m2")] == ["b"]

    store.set_vectors("m1", {"a": np.array([2.0, 2.0])})  # re-embedding replaces
    assert store.vectors("m1", ["a"])["a"].tolist() == [2.0, 2.0]


def test_tag_positions_round_trip(store):
    store.add_items([_item("a")])
    tags = NewsTags(doc_id="a", player_ids=["00-1"], teams=["PIT"], positions=["DB"])
    store.set_tags([tags])

    assert store.tags(["a"]) == [tags]
