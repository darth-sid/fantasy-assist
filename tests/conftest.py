import polars as pl
import pytest

import ffassistant.answering.generate as generate_module
import ffassistant.answering.sources.news as news_module
import ffassistant.answering.sources.recent_stats as recent_stats_module
import ffassistant.ingest.index as index_module
from tests.fake_embedder import FakeEmbedder

TEAM_NAMES = {"CIN": "Cincinnati Bengals", "LA": "Los Angeles Rams", "ARI": "Arizona Cardinals"}
NO_SNAPS = pl.DataFrame(
    schema={"gsis_id": pl.String, "week": pl.Int64, "offense_pct": pl.Float64, "defense_pct": pl.Float64}
)


@pytest.fixture(autouse=True)
def _no_real_embedding_model(monkeypatch):
    """Every test embeds with the fake, so none downloads or loads a model."""
    fake = FakeEmbedder()
    monkeypatch.setattr(index_module, "get_embedder", lambda model, cache_dir: fake)
    monkeypatch.setattr(news_module, "get_embedder", lambda model, cache_dir: fake)


@pytest.fixture(autouse=True)
def _no_real_season_data(monkeypatch):
    """Snap counts, team context, and team names come from nflreadpy; tests that need more patch them."""
    monkeypatch.setattr(recent_stats_module, "snap_pcts", lambda season: NO_SNAPS)
    monkeypatch.setattr(news_module, "team_names", lambda: TEAM_NAMES)
    monkeypatch.setattr(generate_module, "team_names", lambda: TEAM_NAMES)
    monkeypatch.setattr(generate_module, "team_context", lambda ctx, opponent, cutoff: None)
