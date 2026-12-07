"""Records the eval tools read and write: samples, run metadata, and judgments."""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel

Side = Literal["a", "b"]
Outcome = Literal["a", "b", "tie"]
# What a news item is about, for the player and week; listed in priority order.
Category = Literal["player_role", "own_offense", "opponent_defense", "game_context", "unrelated"]
CATEGORIES: tuple[str, ...] = get_args(Category)


class EvalSample(BaseModel):
    """One player to retrieve news for, pinned to a season, week, and corpus snapshot."""

    season: int
    week: int
    as_of: str  # generation time (ISO 8601 UTC); news is cut off and frozen at it
    gsis_id: str  # unique within a samples file, so it keys every judgment
    full_name: str
    position: str


class RunMeta(BaseModel):
    """What a run directory compares, written once to its meta.json."""

    samples: str
    configs: dict[str, dict[str, Any]]  # name -> the overrides merged over the base config, in order
    judge_model: str | None = None  # set for LLM-judged runs
    rubric_version: str | None = None  # hash of the judge's rubric and categories, LLM runs only
    commit: str | None = None  # git HEAD when the run was created; None if unknown (older runs)
    dirty: bool | None = None  # whether the working tree had uncommitted changes then


class Judgment(BaseModel):
    """One blind judgment of a pair: each side's retrieved doc_ids and the winner.
    Identical sides (a == b) are recorded as a tie without being judged."""

    gsis_id: str
    cutoff: str
    a: list[str]  # doc_ids in retrieved order
    b: list[str]
    winner: Outcome

    @property
    def identical(self) -> bool:
        return self.a == self.b


class ItemLabel(BaseModel):
    """The judge's label for one news item."""

    doc_id: str
    published_at: str  # copied from the item, not shown to the judge; scoring decays by it
    category: Category
    same_as_doc_id: str | None  # another item reporting the same news
    reason: str


class SampleLabels(BaseModel):
    """One sample's labeled items, the union of every config's list; scores are computed from these
    plus a scoring file. When every list is the same, nothing is sent to the judge and items is empty."""

    gsis_id: str
    cutoff: str
    lists: dict[str, list[str]]  # config name -> doc_ids in retrieved order
    shown_order: list[str]  # doc_ids in the order the judge saw them
    items: list[ItemLabel]

    @property
    def identical(self) -> bool:
        """Every config retrieved the same items in the same order."""
        return len({tuple(ids) for ids in self.lists.values()}) == 1


class ApprovalJudgment(BaseModel):
    """Whether a human found the LLM judge's labels and the scores they give for a pair acceptable."""

    gsis_id: str
    approved: bool


class ItemAgreement(BaseModel):
    """A human's blind category for one labeled item, compared with the judge's label for it."""

    gsis_id: str
    doc_id: str
    human: Category
