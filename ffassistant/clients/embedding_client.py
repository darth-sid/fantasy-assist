"""Raw fastembed access: local text embedding models."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np


class Embedder:
    """One embedding model: documents and queries embed differently (queries get the model's
    retrieval prefix)."""

    def __init__(self, model_name: str, cache_dir: Path):
        # Imported here so code that never embeds doesn't pay for loading onnxruntime.
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir))

    def documents(self, texts: list[str]) -> list[np.ndarray]:
        return [np.asarray(v, dtype=np.float32) for v in self._model.passage_embed(texts)]

    def query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


@cache
def get_embedder(model_name: str, cache_dir: Path) -> Embedder:
    """The embedder for model_name, loaded once per process; the first load downloads it into cache_dir."""
    return Embedder(model_name, cache_dir)
