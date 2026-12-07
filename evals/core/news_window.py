"""The news window an eval week reads, and whether the collected news reaches back to its start."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl

from ffassistant.answering.sources.schedule import kickoff
from ffassistant.clients.nflreadpy_client import load_schedules
from ffassistant.config import Config
from ffassistant.ingest.store import NewsStore


def week_window(schedules: pl.DataFrame, week: int, window_days: int, now: datetime) -> tuple[datetime, datetime]:
    """Every team's news window for the week together: cutoff = min(now, kickoff) per game, from the
    earliest cutoff minus the window to the latest cutoff."""
    games = schedules.filter((pl.col("game_type") == "REG") & (pl.col("week") == week))
    if games.is_empty():
        raise ValueError(f"no regular-season games in week {week}")
    cutoffs = [
        min(now, datetime.fromisoformat(kickoff(day, time)))
        for day, time in zip(games["gameday"], games["gametime"])
    ]
    return min(cutoffs) - timedelta(days=window_days), max(cutoffs)


def coverage_warning(window_start: datetime, earliest_fetched: str | None, week: int) -> str | None:
    """A warning when the stored news starts after the week's window does (or the store is empty)."""
    if earliest_fetched is not None and datetime.fromisoformat(earliest_fetched) <= window_start:
        return None
    stored = f"the earliest stored item was fetched {earliest_fetched}" if earliest_fetched else "no news is stored"
    return (
        f"warning: week {week}'s news window starts {window_start.isoformat(timespec='seconds')} but {stored}, "
        f"so the start of the window has no collected news"
    )


def news_coverage_warning(cfg: Config, week: int) -> str | None:
    """coverage_warning for a week against the news store in cfg."""
    start, _ = week_window(load_schedules(cfg.season), week, cfg.news.lookback_days, datetime.now(timezone.utc))
    with NewsStore(cfg.news_dir) as store:
        fetched = [item.fetched_at for item in store.items()]
    return coverage_warning(start, min(fetched, default=None), week)
