"""Typed settings loaded from config.yaml; loaded once at each entry point and passed down."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMConfig(_Section):
    """Which provider and models the LLM touch points use."""

    provider: str
    parser_model: str
    answer_model: str
    judge_model: str


class IngestConfig(_Section):
    """Feeds the collector polls, keyed by source name."""

    feeds: dict[str, str]


# A dict ranker fuses the named rankers with reciprocal rank fusion, each with a positive weight.
FusedRankers = dict[Literal["bm25", "dense", "recency"], Annotated[float, Field(gt=0)]]


class NewsConfig(_Section):
    """News retrieval knobs: caps, window, ranker, and query templates."""

    top_k: int
    team_top_k: int
    opponent_top_k: int
    lookback_days: int
    max_summary_chars: int
    ranker: str | FusedRankers  # one ranker's name, or ranker name -> weight to fuse several
    rrf_k: Annotated[int, Field(gt=0)]  # reciprocal rank fusion constant, used when ranker is a dict
    query_team: str
    query_opponent: str
    query_team_dense: str
    query_opponent_dense: str
    embedding_model: str
    embedding_cache_dir: Path

    @field_validator("ranker")
    @classmethod
    def _fuse_at_least_one(cls, ranker: str | dict[str, float]) -> str | dict[str, float]:
        if isinstance(ranker, dict) and not ranker:
            raise ValueError("list at least one ranker to fuse")
        return ranker

    @field_validator("embedding_cache_dir")
    @classmethod
    def _cache_from_repo_root(cls, path: Path) -> Path:
        return REPO_ROOT / path


class Config(_Section):
    """All settings; sections can be passed down on their own."""

    season: int
    default_scoring_format: str
    news_dir: Path
    llm: LLMConfig
    ingest: IngestConfig
    news: NewsConfig

    @field_validator("news_dir")
    @classmethod
    def _from_repo_root(cls, path: Path) -> Path:
        # Resolved against the repo root so cron/launchd runs find the same files from any cwd.
        return REPO_ROOT / path


def _read(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# Maps an override replaces whole instead of merging into: a fused ranker dict lists the rankers,
# so an override naming two of them must drop the third.
_REPLACED = {("news", "ranker")}


def _merge(base: dict[str, Any], override: dict[str, Any], path: tuple[str, ...] = ()) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        here = (*path, key)
        if isinstance(value, dict) and isinstance(merged.get(key), dict) and here not in _REPLACED:
            merged[key] = _merge(merged[key], value, here)
        else:
            merged[key] = value
    return merged


def load_config(path: Path = CONFIG_PATH, overrides: Sequence[Path | dict[str, Any]] = ()) -> Config:
    """Reads a config, deep-merges each override (a file, or the same shape inline) over it in order,
    and validates the result."""
    data = _read(path)
    for override in overrides:
        data = _merge(data, _read(override) if isinstance(override, Path) else override)
    return Config.model_validate(data)
