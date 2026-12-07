"""The news window an eval week reads, and whether the collected news reaches back to its start."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl

from ffassistant.answering.sources.schedule import kickoff
from ffassistant.clients.nflreadpy_client import load_schedules
from ffassistant.config import Config
from ffassistant.ingest.models import PollRecord
from ffassistant.ingest.poll_log import read_polls
from ffassistant.ingest.store import NewsStore

SLOT = timedelta(minutes=15)
LOW_POLL_SHARE = 0.8  # below this share of slots with a poll, a window is flagged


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


def poll_coverage(polls: list[PollRecord], start: datetime, end: datetime) -> tuple[datetime, int, int]:
    """Where the poll log starts counting inside [start, end), the polls recorded from there, and the
    15-minute slots from there; earlier hours are unknown, not missed."""
    known_from = max(start, datetime.fromisoformat(polls[0].at)) if polls else end
    ran = sum(known_from <= datetime.fromisoformat(record.at) < end for record in polls)
    return known_from, ran, int((end - known_from) / SLOT)


def low_poll_warning(polls: list[PollRecord], start: datetime, end: datetime, week: int) -> str | None:
    """A warning when polls ran in under LOW_POLL_SHARE of the window's slots, or none were recorded."""
    known_from, ran, slots = poll_coverage(polls, start, end)
    if slots == 0:
        return f"warning: no polls are recorded in week {week}'s news window, so its collection can't be checked"
    if ran / slots >= LOW_POLL_SHARE:
        return None
    return (
        f"warning: polls ran in only {ran / slots:.0%} of the {slots} 15-minute slots of week {week}'s news "
        f"window (from {known_from.isoformat(timespec='seconds')}), so news may be missing; "
        f"python -m evals.coverage --week {week} shows where"
    )


def coverage_warning(window_start: datetime, earliest_fetched: str | None, week: int) -> str | None:
    """A warning when the stored news starts after the week's window does (or the store is empty)."""
    if earliest_fetched is not None and datetime.fromisoformat(earliest_fetched) <= window_start:
        return None
    stored = f"the earliest stored item was fetched {earliest_fetched}" if earliest_fetched else "no news is stored"
    return (
        f"warning: week {week}'s news window starts {window_start.isoformat(timespec='seconds')} but {stored}, "
        f"so the start of the window has no collected news"
    )


def news_coverage_warnings(cfg: Config, week: int) -> list[str]:
    """Warnings about how well the news store in cfg covers a week's window: its start, and its polls."""
    start, end = week_window(load_schedules(cfg.season), week, cfg.news.lookback_days, datetime.now(timezone.utc))
    with NewsStore(cfg.news_dir) as store:
        fetched = [item.fetched_at for item in store.items()]
    found = [coverage_warning(start, min(fetched, default=None), week), low_poll_warning(read_polls(cfg.news_dir), start, end, week)]
    return [warning for warning in found if warning]
