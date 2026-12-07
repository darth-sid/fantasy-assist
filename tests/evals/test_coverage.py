from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from evals.coverage import coverage_lines, hours, summary_lines, week_window
from ffassistant.ingest.models import FeedPoll, IndexRun, PollRecord

UTC = timezone.utc
# Week 12: Thursday 20:15 ET and Monday 20:15 ET games, plus a week 13 game.
SCHEDULES = pl.DataFrame(
    {
        "game_type": ["REG", "REG", "REG"],
        "week": [12, 12, 13],
        "gameday": ["2026-11-26", "2026-11-30", "2026-12-03"],
        "gametime": ["20:15", "20:15", "20:15"],
    }
)
THU = datetime(2026, 11, 27, 1, 15, tzinfo=UTC)
MON = datetime(2026, 12, 1, 1, 15, tzinfo=UTC)


def _poll(at: datetime, **feeds: FeedPoll) -> PollRecord:
    return PollRecord(at=at.isoformat(timespec="seconds"), feeds=feeds or {"rotowire": FeedPoll(fetched=5, new=1)}, index=IndexRun())


def test_window_spans_every_games_cutoff_minus_the_window():
    start, end = week_window(SCHEDULES, 12, 14, now=datetime(2026, 12, 7, tzinfo=UTC))

    assert (start, end) == (THU - timedelta(days=14), MON)


def test_window_before_kickoff_ends_now():
    now = datetime(2026, 11, 29, tzinfo=UTC)

    assert week_window(SCHEDULES, 12, 14, now) == (THU - timedelta(days=14), now)


def test_week_without_games_raises():
    with pytest.raises(ValueError, match="week 3"):
        week_window(SCHEDULES, 3, 14, datetime(2026, 12, 7, tzinfo=UTC))


def test_hours_count_polls_and_flag_feeds_that_listed_only_new_items():
    start = datetime(2026, 12, 1, 10, 30, tzinfo=UTC)
    polls = [
        _poll(start),
        _poll(start + timedelta(minutes=15)),
        _poll(start + timedelta(minutes=45), rotowire=FeedPoll(fetched=5, new=5)),
        _poll(start - timedelta(minutes=15)),  # before the window
    ]

    grid = hours(polls, start, start + timedelta(hours=2), UTC)

    assert [(h.hour, cell.polls, cell.saturated) for h, cell in grid.items()] == [
        (10, 2, False),
        (11, 1, True),
        (12, 0, False),
    ]


def test_summary_counts_slots_from_the_first_record_and_finds_the_longest_gap():
    start = datetime(2026, 12, 1, 10, tzinfo=UTC)
    first = start + timedelta(hours=1)
    polls = [_poll(first), _poll(first + timedelta(minutes=15)), _poll(first + timedelta(hours=3))]

    lines = summary_lines(polls, start, start + timedelta(hours=5), UTC)

    assert lines[0] == "no poll records before Tue 12-01 11:00; earlier hours are blank"
    assert lines[1] == "polls: 3 of 16 slots ran (19%)"
    assert lines[2] == "longest gap: 2.8 h, Tue 12-01 11:15 to Tue 12-01 14:00"


def test_grid_shades_hours_and_marks_likely_misses():
    start = datetime(2026, 12, 1, 0, tzinfo=UTC)
    polls = [_poll(start + timedelta(minutes=m)) for m in (0, 15, 30, 45)]
    polls.append(_poll(start + timedelta(hours=1), rotowire=FeedPoll(fetched=5, new=5)))

    lines = coverage_lines(polls, 12, 14, start, start + timedelta(hours=3), UTC)

    assert lines[2] == "Tue 12-01  ██░!··" + " " * 42


def test_color_paints_blocks_by_poll_count_and_marks_likely_misses():
    start = datetime(2026, 12, 1, 0, tzinfo=UTC)
    polls = [_poll(start + timedelta(minutes=m)) for m in (0, 15, 30, 45)]
    polls.append(_poll(start + timedelta(hours=1), rotowire=FeedPoll(fetched=5, new=5)))

    row = coverage_lines(polls, 12, 14, start, start + timedelta(hours=3), UTC, color=True)[2]

    green, orange, red = ("\033[38;5;%dm█\033[0m" % c for c in (34, 208, 196))
    assert row.startswith("Tue 12-01  " + green * 2 + orange + "\033[1;95m!\033[0m" + red * 2)
