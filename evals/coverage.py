"""Which 15-minute ingest polls ran in the news window an eval week reads, as a day x hour grid."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

import polars as pl

from ffassistant.answering.sources.schedule import kickoff
from ffassistant.clients.nflreadpy_client import get_current_week, load_schedules
from ffassistant.config import CONFIG_PATH, load_config
from ffassistant.ingest.models import PollRecord
from ffassistant.ingest.poll_log import read_polls

SLOT = timedelta(minutes=15)
HOUR = timedelta(hours=1)
_DAY = "%a %m-%d"
RAN, SATURATED = "ran", "saturated"  # a slot's state; None = no poll ran in it
# One sliver per 15-minute slot, in time order, four per hour.
_SLIVER = "█"
_COLORS = {RAN: 34, SATURATED: 214, None: 196}  # green, amber, red (256-color)
_PLAIN = {RAN: "█", SATURATED: "!", None: "·"}  # without color


@dataclass
class Hour:
    slots: list[str | None] = field(default_factory=lambda: [None] * 4)

    @property
    def polls(self) -> int:
        return sum(slot is not None for slot in self.slots)

    @property
    def saturated(self) -> bool:
        """A feed listed only new items, so older ones likely went unseen."""
        return SATURATED in self.slots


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


def _at(record: PollRecord) -> datetime:
    return datetime.fromisoformat(record.at)


def hours(polls: list[PollRecord], start: datetime, end: datetime, tz: tzinfo) -> dict[datetime, Hour]:
    """Local hour start -> which of its 15-minute slots had a poll, for every hour overlapping [start, end)."""
    first = start.astimezone(tz).replace(minute=0, second=0, microsecond=0)
    grid = {}
    hour = first
    while hour < end:
        grid[hour] = Hour()
        hour = (hour.astimezone(timezone.utc) + HOUR).astimezone(tz)
    for record in polls:
        at = _at(record)
        if start <= at < end:
            local = at.astimezone(tz)
            cell = grid[local.replace(minute=0, second=0, microsecond=0)]
            slot = local.minute // 15
            if any(feed.saturated for feed in record.feeds.values()):
                cell.slots[slot] = SATURATED
            elif cell.slots[slot] is None:
                cell.slots[slot] = RAN
    return grid


def _slot(state: str | None, color: bool) -> str:
    if not color:
        return _PLAIN[state]
    return f"\033[38;5;{_COLORS[state]}m{_SLIVER}\033[0m"


def _cell(hour: datetime, cell: Hour, known_from: datetime, end: datetime, color: bool) -> str:
    """The hour's four slots in order; a slot outside [known_from, end) is blank."""
    utc = hour.astimezone(timezone.utc)
    return "".join(
        _slot(state, color) if known_from < utc + (i + 1) * SLOT and utc + i * SLOT < end else " "
        for i, state in enumerate(cell.slots)
    )


def _legend(color: bool) -> str:
    ran, saturated, missed = (_slot(state, color) for state in (RAN, SATURATED, None))
    return (
        f"one mark per 15-minute slot: {ran} poll ran  {saturated} ran, but a feed listed only new "
        f"items (older ones likely missed)  {missed} no poll"
    )


def grid_lines(grid: dict[datetime, Hour], known_from: datetime, end: datetime, color: bool = False) -> list[str]:
    header = [" "] * 96
    for h in range(0, 24, 2):
        header[h * 4 : h * 4 + 2] = f"{h:02d}"
    lines = [" " * 11 + "".join(header).rstrip()]
    days: dict[str, list[str]] = {}
    for hour, cell in grid.items():
        row = days.setdefault(hour.strftime(_DAY), ["    "] * 24)
        row[hour.hour] = _cell(hour, cell, known_from, end, color)
    lines += [f"{day:<11}{''.join(row)}" for day, row in days.items()]
    return lines


def _local(at: datetime, tz: tzinfo) -> str:
    return at.astimezone(tz).strftime(f"{_DAY} %H:%M")


def summary_lines(polls: list[PollRecord], start: datetime, end: datetime, tz: tzinfo) -> list[str]:
    known_from = max(start, _at(polls[0])) if polls else end
    inside = [r for r in polls if known_from <= _at(r) < end]
    lines = []
    if known_from > start:
        lines.append(f"no poll records before {_local(known_from, tz)}; earlier hours are blank")
    slots = int((end - known_from) / SLOT)
    share = f" ({len(inside) / slots:.0%})" if slots else ""
    lines.append(f"polls: {len(inside)} of {slots} slots ran{share}")
    times = [known_from, *(_at(r) for r in inside), end]
    gap_start, gap_end = max(zip(times, times[1:]), key=lambda pair: pair[1] - pair[0])
    lines.append(
        f"longest gap: {(gap_end - gap_start) / HOUR:.1f} h, "
        f"{_local(gap_start, tz)} to {_local(gap_end, tz)}"
    )
    saturated: dict[str, int] = {}
    for record in inside:
        for name, feed in record.feeds.items():
            saturated[name] = saturated.get(name, 0) + feed.saturated
    counts = ", ".join(f"{name} {n}" for name, n in saturated.items()) or "none"
    lines.append(f"polls where a feed listed only new items (older ones likely missed): {counts}")
    return lines


def coverage_lines(
    polls: list[PollRecord],
    week: int,
    window_days: int,
    start: datetime,
    end: datetime,
    tz: tzinfo,
    color: bool = False,
) -> list[str]:
    known_from = max(start, _at(polls[0])) if polls else end
    title = (
        f"Week {week} news window ({window_days} days before each cutoff): "
        f"{_local(start, tz)} to {_local(end, tz)}, local time"
    )
    grid = hours(polls, start, end, tz)
    return [
        title,
        *grid_lines(grid, known_from, end, color),
        "",
        *summary_lines(polls, start, end, tz),
        _legend(color),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.coverage", description=__doc__)
    parser.add_argument("--week", type=int, help="eval week (default: the current or upcoming week)")
    parser.add_argument("--days", type=int, help="days of news before each cutoff (default: news.lookback_days)")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config file to use")
    args = parser.parse_args()

    cfg = load_config(args.config)
    week = args.week or get_current_week()
    days = args.days or cfg.news.lookback_days
    tz = datetime.now().astimezone().tzinfo
    start, end = week_window(load_schedules(cfg.season), week, days, datetime.now(timezone.utc))
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    print("\n".join(coverage_lines(read_polls(cfg.news_dir), week, days, start, end, tz, color)))


if __name__ == "__main__":
    main()
