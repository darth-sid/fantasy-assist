from datetime import datetime, timedelta, timezone

from evals.coverage import coverage_lines, hours, summary_lines
from ffassistant.ingest.models import FeedPoll, IndexRun, PollRecord

UTC = timezone.utc


def _poll(at: datetime, **feeds: FeedPoll) -> PollRecord:
    return PollRecord(at=at.isoformat(timespec="seconds"), feeds=feeds or {"rotowire": FeedPoll(fetched=5, new=1)}, index=IndexRun())


def test_hours_count_polls_and_flag_feeds_that_listed_only_new_items():
    start = datetime(2026, 12, 1, 10, 30, tzinfo=UTC)
    polls = [
        _poll(start),
        _poll(start + timedelta(minutes=15)),
        _poll(start + timedelta(minutes=45), rotowire=FeedPoll(fetched=5, new=5)),
        _poll(start - timedelta(minutes=15)),  # before the window
    ]

    grid = hours(polls, start, start + timedelta(hours=2), UTC)

    assert [(h.hour, cell.slots) for h, cell in grid.items()] == [
        (10, [None, None, "ran", "ran"]),
        (11, [None, "saturated", None, None]),
        (12, [None, None, None, None]),
    ]


def test_summary_counts_slots_from_the_first_record_and_finds_the_longest_gap():
    start = datetime(2026, 12, 1, 10, tzinfo=UTC)
    first = start + timedelta(hours=1)
    polls = [_poll(first), _poll(first + timedelta(minutes=15)), _poll(first + timedelta(hours=3))]

    lines = summary_lines(polls, start, start + timedelta(hours=5), UTC)

    assert lines[0] == "no poll records before Tue 12-01 11:00; earlier hours are blank"
    assert lines[1] == "polls: 3 of 16 slots ran (19%)"
    assert lines[2] == "longest gap: 2.8 h, Tue 12-01 11:15 to Tue 12-01 14:00"


def test_each_slot_is_one_mark_in_time_order():
    start = datetime(2026, 12, 1, 0, tzinfo=UTC)
    polls = [_poll(start + timedelta(minutes=m)) for m in (0, 15, 45)]
    polls.append(_poll(start + timedelta(hours=1, minutes=20), rotowire=FeedPoll(fetched=5, new=5)))

    row = coverage_lines(polls, 12, 14, start, start + timedelta(hours=2), UTC)[2]

    assert row == "Tue 12-01  ██·█·!··" + "    " * 22


def _sliver(color):
    return f"\033[38;5;{color}m█\033[0m"


GREEN, AMBER, RED = (_sliver(c) for c in (34, 214, 196))


def test_color_paints_each_slot():
    start = datetime(2026, 12, 1, 0, tzinfo=UTC)
    polls = [_poll(start), _poll(start + timedelta(minutes=30), rotowire=FeedPoll(fetched=5, new=5))]

    row = coverage_lines(polls, 12, 14, start, start + timedelta(hours=1), UTC, color=True)[2]

    assert row == "Tue 12-01  " + GREEN + RED + AMBER + RED + "    " * 23


def test_slots_outside_the_known_range_are_blank():
    start = datetime(2026, 12, 1, 0, 30, tzinfo=UTC)

    row = coverage_lines([_poll(start)], 12, 14, start, start + timedelta(minutes=30), UTC)[2]

    assert row == "Tue 12-01    █·" + "    " * 23
