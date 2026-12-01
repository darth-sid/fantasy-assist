"""Code-side scoring of labeled items: category weights, recency decay, one credit per same-news group."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from evals.models import ItemLabel, Outcome, PairLabels

SCORING_PATH = Path(__file__).resolve().parents[1] / "scoring.yaml"


class Weights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    player_role: float
    own_offense: float
    opponent_defense: float
    game_context: float
    unrelated: float


class Scoring(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: Weights
    half_life_days: float
    tie_margin: float
    redundancy_penalty: float


def load_scoring(path: Path = SCORING_PATH) -> Scoring:
    return Scoring.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def contribution(category: str, age_days: float, scoring: Scoring) -> float:
    """The category's weight, halved every half_life_days of age; negative weights don't decay."""
    weight = getattr(scoring.weights, category)
    if weight <= 0:
        return weight
    return weight * 0.5 ** (age_days / scoring.half_life_days)


def groups(items: list[ItemLabel]) -> dict[str, str]:
    """Each doc_id's group, following same_as links transitively; unlinked items are their own group."""
    parent = {item.doc_id: item.doc_id for item in items}

    def root(doc_id: str) -> str:
        while parent[doc_id] != doc_id:
            doc_id = parent[doc_id]
        return doc_id

    for item in items:
        if item.same_as_doc_id is not None:
            parent[root(item.doc_id)] = root(item.same_as_doc_id)
    return {doc_id: root(doc_id) for doc_id in parent}


def age_days(labels: PairLabels, item: ItemLabel) -> float:
    """How long before the pair's cutoff the item was published, in days."""
    age = datetime.fromisoformat(labels.cutoff) - datetime.fromisoformat(item.published_at)
    return age.total_seconds() / 86400


def redundant(labels: PairLabels) -> tuple[int, int]:
    """(A, B): how many of each side's items repeat a same_as group already on that side."""
    group = groups(labels.items)

    def side(doc_ids: list[str]) -> int:
        return len(doc_ids) - len({group[doc_id] for doc_id in doc_ids})

    return side(labels.a), side(labels.b)


def scores(labels: PairLabels, scoring: Scoring, decay: bool = True) -> tuple[float, float]:
    """(A, B): per side, the largest contribution among its items in each group, summed over groups,
    plus redundancy_penalty per redundant item. decay=False scores items as if published at the cutoff."""
    if labels.identical:
        return 0.0, 0.0
    group = groups(labels.items)
    value = {
        item.doc_id: contribution(item.category, age_days(labels, item) if decay else 0, scoring)
        for item in labels.items
    }

    def side(doc_ids: list[str]) -> float:
        best: dict[str, float] = {}
        for doc_id in doc_ids:
            g = group[doc_id]
            best[g] = max(best.get(g, value[doc_id]), value[doc_id])
        return sum(best.values())

    penalty_a, penalty_b = (n * scoring.redundancy_penalty for n in redundant(labels))
    return side(labels.a) + penalty_a, side(labels.b) + penalty_b


def scored_winner(labels: PairLabels, scoring: Scoring) -> Outcome:
    """The higher-scoring config, or tie within tie_margin (always tie for identical sides)."""
    score_a, score_b = scores(labels, scoring)
    if labels.identical or abs(score_a - score_b) <= scoring.tie_margin:
        return "tie"
    return "a" if score_a > score_b else "b"
