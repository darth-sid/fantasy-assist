"""Shared loop for checking an LLM-labeled run by hand: draw random samples or items, rebuild, ask."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

from evals.core.models import SampleLabels
from evals.core.pairs import Retrieval, rebuild
from evals.core.run_store import RunStore
from evals.core.tui import read_key
from ffassistant.config import Config


@dataclass
class Review(ABC):
    """Draws a run's review units (samples or items, per check) at random from its labeled samples,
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
        # Samples whose lists were all the same were never sent to the judge, so there's nothing to review.
        pool = [
            (labels, key)
            for labels in store.labels()
            if not labels.identical
            for key in self.keys(labels)
            if key not in done
        ]
        self.rng.shuffle(pool)

        retrievals: dict[str, Retrieval | None] = {}
        recorded = len(done)
        for labels, key in pool:
            if recorded >= n:
                break
            if labels.gsis_id not in retrievals:
                retrievals[labels.gsis_id] = rebuild(samples[labels.gsis_id], labels.lists, self.cfg)
            retrieval = retrievals[labels.gsis_id]
            if retrieval is None:
                continue
            record = self.ask(labels, key, retrieval, f"{self.name} {recorded + 1}/{n}")
            if record is None:
                break
            self.append(store, record)
            recorded += 1
        return self.load(store)

    @abstractmethod
    def keys(self, labels: SampleLabels) -> list[tuple[str, ...]]:
        """The units of a labeled sample this check asks about, as record keys."""

    @abstractmethod
    def key(self, record: BaseModel) -> tuple[str, ...]:
        """The unit a stored record answers."""

    @abstractmethod
    def ask(
        self, labels: SampleLabels, key: tuple[str, ...], retrieval: Retrieval, title: str
    ) -> BaseModel | None:
        """The record for one unit, or None if the user quit."""

    @abstractmethod
    def load(self, store: RunStore) -> list[BaseModel]: ...

    @abstractmethod
    def append(self, store: RunStore, record: BaseModel) -> None: ...
