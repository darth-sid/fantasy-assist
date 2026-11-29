"""Shared loop for checking an LLM-judged run by hand: draw random judged pairs, rebuild, ask."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

from evals.models import LLMJudgment
from evals.pairs import Pair, rebuild_pair
from evals.run_store import RunStore
from evals.tui import read_key
from ffassistant.config import Config


@dataclass
class Review(ABC):
    """Draws a run's judged pairs at random, rebuilt exactly as the judge saw them, and asks
    about each until n are recorded; a rerun continues toward n, and q stops early."""

    name: ClassVar[str]

    cfg: Config
    read_key: Callable[[], str] = read_key
    rng: random.Random = field(default_factory=random.Random)

    def run(self, run_dir: Path, n: int) -> list[BaseModel]:
        store = RunStore.open(run_dir)
        if store.meta.judge_model is None:
            raise ValueError(f"{run_dir} is not an LLM-judged run")
        samples = {s.gsis_id: s for s in store.samples()}
        done = {r.gsis_id for r in self.load(store)}
        # Identical pairs were never sent to the judge, so there's nothing to review.
        pool = [j for j in store.judgments(LLMJudgment) if not j.identical and j.gsis_id not in done]
        self.rng.shuffle(pool)

        recorded = len(done)
        for judgment in pool:
            if recorded >= n:
                break
            pair = rebuild_pair(samples[judgment.gsis_id], judgment.a, judgment.b, self.cfg)
            if pair is None:
                continue
            record = self.ask(judgment, pair, f"{self.name} {recorded + 1}/{n}")
            if record is None:
                break
            self.append(store, record)
            recorded += 1
        return self.load(store)

    @abstractmethod
    def ask(self, judgment: LLMJudgment, pair: Pair, title: str) -> BaseModel | None:
        """The record for one pair, or None if the user quit."""

    @abstractmethod
    def load(self, store: RunStore) -> list[BaseModel]: ...

    @abstractmethod
    def append(self, store: RunStore, record: BaseModel) -> None: ...
