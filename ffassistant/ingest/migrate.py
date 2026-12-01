"""One-off import of the old JSONL news history into the news database, then a full re-tag."""

from __future__ import annotations

import argparse
from pathlib import Path

from ffassistant.config import CONFIG_PATH, load_config
from ffassistant.ingest.index import index
from ffassistant.ingest.models import NewsItem
from ffassistant.ingest.store import NewsStore

LEGACY_ITEMS = "items.jsonl"


def migrate(news_dir: Path) -> int:
    """Imports news_dir/items.jsonl into the store, skipping stored doc_ids; returns how many were new."""
    path = news_dir / LEGACY_ITEMS
    lines = path.read_text(encoding="utf-8").splitlines()
    with NewsStore(news_dir) as store:
        return store.add_items(NewsItem.model_validate_json(line) for line in lines if line.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m ffassistant.ingest.migrate")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config file to use")
    args = parser.parse_args()
    cfg = load_config(args.config)
    print(f"imported {migrate(cfg.news_dir)} items from {cfg.news_dir / LEGACY_ITEMS}")
    # Tags are derivable from the items, so they're regenerated rather than imported.
    tagged, embedded = index(cfg, rebuild=True)
    print(f"tagged {tagged} items, embedded {embedded}")
