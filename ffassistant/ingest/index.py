from __future__ import annotations

import argparse
from pathlib import Path

from ffassistant.clients.embedding_client import get_embedder
from ffassistant.config import CONFIG_PATH, Config, load_config
from ffassistant.ingest.gazetteer import load_gazetteer
from ffassistant.ingest.models import NewsItem
from ffassistant.ingest.store import NewsStore
from ffassistant.ingest.tag import tag


def embedding_text(item: NewsItem) -> str:
    """What gets embedded for an item: its title and full summary, minus boilerplate."""
    return f"{item.title}. {item.body}" if item.body else item.title


def index(cfg: Config, rebuild: bool = False) -> tuple[int, int]:
    """Tags, then embeds, every item not done yet (all of them with rebuild).
    Returns (tagged, embedded) counts; tags are saved before embedding starts."""
    gazetteer = load_gazetteer(cfg.season)
    model = cfg.news.embedding_model
    with NewsStore(cfg.news_dir) as store:
        if rebuild:
            tags = [tag(item, gazetteer) for item in store.items()]
            store.replace_tags(tags)
        else:
            tags = [tag(item, gazetteer) for item in store.items(tagged=False)]
            store.set_tags(tags)

        to_embed = store.items() if rebuild else store.items(unembedded=model)
        # The model only loads when there's something to embed, so a quiet poll stays fast.
        if to_embed:
            vectors = get_embedder(model, cfg.news.embedding_cache_dir).documents([embedding_text(i) for i in to_embed])
            store.set_vectors(model, {i.doc_id: v for i, v in zip(to_embed, vectors)})
    return len(tags), len(to_embed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m ffassistant.ingest.index")
    parser.add_argument("--rebuild", action="store_true", help="re-tag every stored item")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config file to use")
    args = parser.parse_args()
    tagged, embedded = index(load_config(args.config), rebuild=args.rebuild)
    print(f"tagged {tagged} items, embedded {embedded}")
