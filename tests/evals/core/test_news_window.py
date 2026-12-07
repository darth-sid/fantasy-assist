from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from evals.core.news_window import coverage_warning, low_poll_warning, poll_coverage, week_window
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


def test_window_spans_every_games_cutoff_minus_the_window():
    start, end = week_window(SCHEDULES, 12, 14, now=datetime(2026, 12, 7, tzinfo=UTC))

    assert (start, end) == (THU - timedelta(days=14), MON)


def test_window_before_kickoff_ends_now():
    now = datetime(2026, 11, 29, tzinfo=UTC)

    assert week_window(SCHEDULES, 12, 14, now) == (THU - timedelta(days=14), now)


def test_week_without_games_raises():
    with pytest.raises(ValueError, match="week 3"):
        week_window(SCHEDULES, 3, 14, datetime(2026, 12, 7, tzinfo=UTC))


def test_no_warning_when_stored_news_reaches_the_window_start():
    start = THU - timedelta(days=14)

    assert coverage_warning(start, start.isoformat(), 12) is None
    assert coverage_warning(start, (start - timedelta(days=3)).isoformat(), 12) is None


def test_warning_names_the_week_window_start_and_earliest_item():
    start = THU - timedelta(days=14)
    earliest = (start + timedelta(days=2)).isoformat()

    warning = coverage_warning(start, earliest, 12)

    assert "week 12" in warning and start.isoformat(timespec="seconds") in warning and earliest in warning


def test_warning_when_the_store_is_empty():
    assert "no news is stored" in coverage_warning(THU, None, 12)


def _polls(start: datetime, minutes: list[int]) -> list[PollRecord]:
    return [
        PollRecord(at=(start + timedelta(minutes=m)).isoformat(timespec="seconds"),
                   feeds={"rotowire": FeedPoll(fetched=5, new=1)}, index=IndexRun())
        for m in minutes
    ]


def test_poll_coverage_counts_from_the_first_recorded_poll():
    start, end = THU, THU + timedelta(hours=2)  # 8 slots
    polls = _polls(THU + timedelta(hours=1), [0, 15, 30])

    known_from, ran, slots = poll_coverage(polls, start, end)

    assert (known_from, ran, slots) == (THU + timedelta(hours=1), 3, 4)


def test_poll_coverage_ignores_polls_outside_the_window():
    polls = _polls(THU, [-15, 0, 15, 120])

    assert poll_coverage(polls, THU - timedelta(hours=1), THU + timedelta(hours=2))[1:] == (3, 9)
    assert poll_coverage(polls, THU, THU + timedelta(hours=2))[1] == 2


def test_no_low_poll_warning_at_or_above_the_threshold():
    end = THU + timedelta(hours=5)  # 20 slots; 16 is exactly 80%
    polls = _polls(THU, list(range(0, 16 * 15, 15)))

    assert low_poll_warning(polls, THU, end, 12) is None


def test_low_poll_warning_names_the_share_and_where_to_look():
    end = THU + timedelta(hours=5)
    polls = _polls(THU, list(range(0, 15 * 15, 15)))  # 15 of 20 slots

    warning = low_poll_warning(polls, THU, end, 12)

    assert "only 75% of the 20 15-minute slots of week 12's news window" in warning
    assert "python -m evals.coverage --week 12" in warning


def test_low_poll_warning_when_no_polls_were_recorded():
    assert "no polls are recorded in week 12's" in low_poll_warning([], THU, MON, 12)


def test_news_coverage_warnings_combine_the_store_and_the_poll_log(monkeypatch, tmp_path):
    import evals.core.news_window as window_module
    from ffassistant.ingest.models import NewsItem
    from ffassistant.ingest.poll_log import append_poll
    from ffassistant.ingest.store import NewsStore
    from tests.helpers import with_news_dir

    def item(doc_id: str, fetched: datetime) -> NewsItem:
        stamp = fetched.isoformat(timespec="seconds")
        return NewsItem(doc_id=doc_id, url=f"https://x/{doc_id}", source="espn", title="t", summary="",
                        published_at=stamp, fetched_at=stamp, raw={})

    monkeypatch.setattr(window_module, "load_schedules", lambda season: SCHEDULES)
    cfg = with_news_dir(tmp_path / "news")
    start = THU - timedelta(days=cfg.news.lookback_days)
    with NewsStore(cfg.news_dir) as store:
        store.add_items([item("late", start + timedelta(days=1))])
    for record in _polls(start + timedelta(days=1), [0]):
        append_poll(cfg.news_dir, record)

    warnings = window_module.news_coverage_warnings(cfg, 12)

    assert len(warnings) == 2 and "earliest stored item" in warnings[0] and "slots of week 12" in warnings[1]


def test_no_warnings_when_the_store_and_polls_cover_the_window(monkeypatch, tmp_path):
    import evals.core.news_window as window_module
    from ffassistant.ingest.models import NewsItem
    from ffassistant.ingest.poll_log import append_poll
    from ffassistant.ingest.store import NewsStore
    from tests.helpers import with_news_dir

    monkeypatch.setattr(window_module, "load_schedules", lambda season: SCHEDULES)
    cfg = with_news_dir(tmp_path / "news")
    start = THU - timedelta(days=cfg.news.lookback_days)
    stamp = (start - timedelta(hours=1)).isoformat(timespec="seconds")
    with NewsStore(cfg.news_dir) as store:
        store.add_items([NewsItem(doc_id="e", url="https://x/e", source="espn", title="t", summary="",
                                  published_at=stamp, fetched_at=stamp, raw={})])
    slots = int((MON - start) / timedelta(minutes=15))
    for record in _polls(start, [15 * i for i in range(slots)]):
        append_poll(cfg.news_dir, record)

    assert window_module.news_coverage_warnings(cfg, 12) == []
