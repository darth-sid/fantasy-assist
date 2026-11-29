from ffassistant.ingest.migrate import LEGACY_ITEMS, migrate
from ffassistant.ingest.models import NewsItem
from ffassistant.ingest.store import NewsStore


def _item(doc_id: str) -> NewsItem:
    return NewsItem(
        doc_id=doc_id, url=f"https://x/{doc_id}", source="espn", title="t", summary="s",
        published_at="2026-11-06T00:00:00+00:00", fetched_at="2026-11-06T00:01:00+00:00",
        raw={"title": "t", "summary": None, "link": f"https://x/{doc_id}", "published": None},
    )


def test_imports_legacy_items_once_and_leaves_the_file(tmp_path):
    legacy = tmp_path / LEGACY_ITEMS
    legacy.write_text("".join(_item(d).model_dump_json() + "\n" for d in ("a", "b")) + "\n")

    assert migrate(tmp_path) == 2
    assert migrate(tmp_path) == 0  # safe to rerun

    with NewsStore(tmp_path) as store:
        assert store.items(doc_ids=["a"]) == [_item("a")]
        assert store.items(tagged=False) != []  # tags come from the re-tag step, not the import
    assert legacy.exists()
