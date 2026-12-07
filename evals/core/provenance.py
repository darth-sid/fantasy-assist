"""Where a run was made: the git commit and whether the working tree had uncommitted changes."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ffassistant.config import REPO_ROOT


def git_state(repo: Path = REPO_ROOT) -> tuple[str | None, bool | None]:
    """The repo's HEAD commit and whether it has uncommitted changes (untracked files included);
    (None, None) when git can't say."""
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, dirty


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()
