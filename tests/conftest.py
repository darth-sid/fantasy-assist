import pytest

import ffassistant.answering.sources.news as news_module
import ffassistant.ingest.index as index_module
from tests.fake_embedder import FakeEmbedder


@pytest.fixture(autouse=True)
def _no_real_embedding_model(monkeypatch):
    """Every test embeds with the fake, so none downloads or loads a model."""
    fake = FakeEmbedder()
    monkeypatch.setattr(index_module, "get_embedder", lambda model, cache_dir: fake)
    monkeypatch.setattr(news_module, "get_embedder", lambda model, cache_dir: fake)
