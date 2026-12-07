from pathlib import Path

from ffassistant.config import Config, load_config

# The repo config with the ranker pinned, so tests don't depend on which ranker config.yaml uses.
CFG = load_config(overrides=[{"news": {"ranker": "bm25"}}])


def with_news(cfg: Config = CFG, **overrides) -> Config:
    """A copy of cfg with some news settings replaced."""
    return cfg.model_copy(update={"news": cfg.news.model_copy(update=overrides)})


def with_news_dir(news_dir: Path, cfg: Config = CFG) -> Config:
    """A copy of cfg reading and writing news under news_dir."""
    return cfg.model_copy(update={"news_dir": news_dir})
