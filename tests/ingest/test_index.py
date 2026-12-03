import numpy as np

import ffassistant.ingest.index as index_module
from ffassistant.ingest.store import NewsStore
from ffassistant.ingest.gazetteer import Gazetteer
from ffassistant.ingest.index import embedding_text, index
from ffassistant.config import Config
from ffassistant.ingest.models import NewsItem, NewsTags
from tests.helpers import with_news_dir


def _item(doc_id: str, title: str) -> NewsItem:
    return NewsItem(
        doc_id=doc_id,
        url=f"https://example.com/{doc_id}",
        source="espn",
        title=title,
        summary="",
        published_at="2026-11-06T00:00:00+00:00",
        fetched_at="2026-11-06T00:00:00+00:00",
        raw={},
    )


def _tags(news_dir):
    with NewsStore(news_dir) as store:
        return store.tags()


def _setup(monkeypatch, tmp_path) -> Config:
    gazetteer = Gazetteer(players={}, teams={"Raiders": "LV", "Bills": "BUF"})
    monkeypatch.setattr(index_module, "load_gazetteer", lambda season: gazetteer)
    with NewsStore(tmp_path) as store:
        store.add_items([_item("a", "Raiders win"), _item("b", "Bills win")])
        store.set_tags([NewsTags(doc_id="a", player_ids=[], teams=["OLD"])])
    return with_news_dir(tmp_path)


def test_catch_up_tags_only_untagged_items(monkeypatch, tmp_path):
    cfg = _setup(monkeypatch, tmp_path)

    assert index(cfg) == (1, 2)  # tags b only; embeds both, since neither had a vector
    assert {t.doc_id: t.teams for t in _tags(tmp_path)} == {"a": ["OLD"], "b": ["BUF"]}


def test_rebuild_retags_everything(monkeypatch, tmp_path):
    cfg = _setup(monkeypatch, tmp_path)

    assert index(cfg, rebuild=True) == (2, 2)
    assert [(t.doc_id, t.teams) for t in _tags(tmp_path)] == [("a", ["LV"]), ("b", ["BUF"])]


def test_catch_up_embeds_only_items_without_a_vector(monkeypatch, tmp_path):
    cfg = _setup(monkeypatch, tmp_path)
    index(cfg)

    assert index(cfg) == (0, 0)
    with NewsStore(tmp_path) as store:
        vectors = store.vectors(cfg.news.embedding_model, ["a", "b"])
    assert set(vectors) == {"a", "b"} and vectors["a"].dtype == "float32"


def test_embedding_text_is_title_and_summary_without_boilerplate():
    item = _item("a", "Raiders win").model_copy(
        update={"summary": "Big night. Visit RotoWire.com for more analysis on this update."}
    )

    assert embedding_text(item, None) == "Raiders win. Big night."
    tags = NewsTags(doc_id="a", player_ids=["cb"], teams=["LV"], positions=["DB"])
    assert embedding_text(item, tags) == "Raiders win. Big night. cornerback safety secondary defense"


def test_embedded_text_carries_the_tagged_players_positions(monkeypatch, tmp_path):
    cfg = _setup(monkeypatch, tmp_path)
    with NewsStore(tmp_path) as store:
        store.set_tags([NewsTags(doc_id="b", player_ids=["cb"], teams=["BUF"], positions=["DB"])])
    embedded: list[str] = []

    class Recording:
        def documents(self, texts):
            embedded.extend(texts)
            return [np.ones(4, dtype=np.float32) for _ in texts]

    monkeypatch.setattr(index_module, "get_embedder", lambda model, cache_dir: Recording())

    assert index(cfg) == (0, 2)

    assert embedded == ["Raiders win", "Bills win cornerback safety secondary defense"]
    with NewsStore(tmp_path) as store:
        assert set(store.vectors(cfg.news.embedding_model, ["a", "b"])) == {"a", "b"}
