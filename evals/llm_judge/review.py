"""Shared loop for checking an LLM-labeled run by hand: draw random pairs or items, rebuild, ask."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

from evals.models import PairLabels
from evals.pairs import Pair, rebuild_pair
from evals.run_store import RunStore
from evals.tui import read_key
from ffassistant.config import Config


@dataclass
class Review(ABC):
    """Draws a run's review units (pairs or items, per check) at random from its labeled pairs,
    rebuilt from their recorded doc_ids, and asks about each until n are recorded; a rerun
    continues toward n, and q stops early. cfg supplies the news store."""

    name: ClassVar[str]

    cfg: Config
    read_key: Callable[[], str] = read_key
    rng: random.Random = field(default_factory=random.Random)

    def run(self, run_dir: Path, n: int) -> list[BaseModel]:
        store = RunStore.open(run_dir)
        if store.meta.judge_model is None:
            raise ValueError(f"{run_dir} is not an LLM-labeled run")
        samples = {s.gsis_id: s for s in store.samples()}
        done = {self.key(record) for record in self.load(store)}
        # Identical pairs were never sent to the judge, so there's nothing to review.
        pool = [
            (labels, key)
            for labels in store.labels()
            if not labels.identical
            for key in self.keys(labels)
            if key not in done
        ]
        self.rng.shuffle(pool)

        pairs: dict[str, Pair | None] = {}
        recorded = len(done)
        for labels, key in pool:
            if recorded >= n:
                break
            if labels.gsis_id not in pairs:
                pairs[labels.gsis_id] = rebuild_pair(samples[labels.gsis_id], labels.a, labels.b, self.cfg)
            pair = pairs[labels.gsis_id]
            if pair is None:
                continue
            record = self.ask(labels, key, pair, f"{self.name} {recorded + 1}/{n}")
            if record is None:
                break
            self.append(store, record)
            recorded += 1
        return self.load(store)

    @abstractmethod
    def keys(self, labels: PairLabels) -> list[tuple[str, ...]]:
        """The units of a labeled pair this check asks about, as record keys."""

    @abstractmethod
    def key(self, record: BaseModel) -> tuple[str, ...]:
        """The unit a stored record answers."""

    @abstractmethod
    def ask(self, labels: PairLabels, key: tuple[str, ...], pair: Pair, title: str) -> BaseModel | None:
        """The record for one unit, or None if the user quit."""

    @abstractmethod
    def load(self, store: RunStore) -> list[BaseModel]: ...

    @abstractmethod
    def append(self, store: RunStore, record: BaseModel) -> None: ...
