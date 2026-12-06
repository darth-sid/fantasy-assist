"""A stored eval: the week and sample draw, and the configs to compare, the first being the baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ffassistant.config import REPO_ROOT


class EvalSpec(BaseModel):
    """Read from evals/data/specs/<name>.yaml; each config is an override file (relative to the repo root)
    or the same overrides inline, merged over the base config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    week: int
    n: int = 30
    seed: int = 0
    min_ppg: float = 5.0
    recheck: int = Field(5, ge=0)  # labeled pairs re-labeled to measure judge reliability; 0 skips it
    configs: dict[str, Path | dict[str, Any]]  # name -> overrides; the first is the baseline

    @field_validator("configs")
    @classmethod
    def _at_least_two(cls, configs: dict[str, Any]) -> dict[str, Any]:
        if len(configs) < 2:
            raise ValueError("an eval compares at least two configs")
        return configs

    def overrides(self) -> dict[str, dict[str, Any]]:
        """Each config's overrides as data, files read, in spec order."""
        return {
            name: yaml.safe_load((REPO_ROOT / value).read_text(encoding="utf-8")) or {}
            if isinstance(value, Path)
            else value
            for name, value in self.configs.items()
        }


def load_spec(path: Path) -> EvalSpec:
    return EvalSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
