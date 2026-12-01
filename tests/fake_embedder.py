"""A deterministic stand-in for the fastembed model: a hashed bag of words, so texts sharing words
are similar and no model is ever downloaded in tests."""

import re
import zlib

import numpy as np

DIMS = 64


class FakeEmbedder:
    model_name = "fake"

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMS, dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % DIMS] += 1.0
        return vector

    def documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._embed(t) for t in texts]

    def query(self, text: str) -> np.ndarray:
        return self._embed(text)
