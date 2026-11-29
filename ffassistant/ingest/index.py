from __future__ import annotations

import argparse
from pathlib import Path

from ffassistant.config import CONFIG_PATH, Config, load_config
from ffassistant.ingest.gazetteer import load_gazetteer
from ffassistant.ingest.store import NewsStore
from ffassistant.ingest.tag import tag


def index(cfg: Config, rebuild: bool = False) -> int:
    """Tags untagged items (or re-tags all with rebuild) and returns how many were tagged."""
    gazetteer = load_gazetteer(cfg.season)
    with NewsStore(cfg.news_dir) as store:
        if rebuild:
            tags = [tag(item, gazetteer) for item in store.items()]
            store.replace_tags(tags)
        else:
            tags = [tag(item, gazetteer) for item in store.items(tagged=False)]
            store.set_tags(tags)
    return len(tags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m ffassistant.ingest.index")
    parser.add_argument("--rebuild", action="store_true", help="re-tag every stored item")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config file to use")
    args = parser.parse_args()
    print(f"tagged {index(load_config(args.config), rebuild=args.rebuild)} items")
