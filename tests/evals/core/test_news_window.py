from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from evals.core.news_window import coverage_warning, week_window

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


def test_news_coverage_warning_reads_the_earliest_fetch_from_the_store(monkeypatch, tmp_path):
    import evals.core.news_window as window_module
    from ffassistant.ingest.models import NewsItem
    from ffassistant.ingest.store import NewsStore
    from tests.helpers import CFG, with_news_dir

    def item(doc_id: str, fetched: datetime) -> NewsItem:
        stamp = fetched.isoformat(timespec="seconds")
        return NewsItem(doc_id=doc_id, url=f"https://x/{doc_id}", source="espn", title="t", summary="",
                        published_at=stamp, fetched_at=stamp, raw={})

    monkeypatch.setattr(window_module, "load_schedules", lambda season: SCHEDULES)
    cfg = with_news_dir(tmp_path / "news")
    start = THU - timedelta(days=cfg.news.lookback_days)
    with NewsStore(cfg.news_dir) as store:
        store.add_items([item("late", start + timedelta(days=1))])
    assert "week 12" in window_module.news_coverage_warning(cfg, 12)

    with NewsStore(cfg.news_dir) as store:
        store.add_items([item("early", start - timedelta(hours=1))])
    assert window_module.news_coverage_warning(cfg, 12) is None
