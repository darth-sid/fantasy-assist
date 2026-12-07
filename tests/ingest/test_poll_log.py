from ffassistant.ingest.models import FeedPoll, IndexRun, PollRecord
from ffassistant.ingest.poll_log import POLL_LOG, append_poll, read_polls


def _record(at, **feeds):
    return PollRecord(at=at, feeds=feeds, index=IndexRun())


def test_no_log_reads_as_no_polls(tmp_path):
    assert read_polls(tmp_path / "news") == []


def test_records_round_trip_oldest_first(tmp_path):
    later = _record("2026-12-07T20:28:03+00:00", rotowire=FeedPoll(fetched=5, new=1))
    earlier = _record("2026-12-07T20:13:00+00:00", espn=FeedPoll(error="timeout"))
    append_poll(tmp_path, later)
    append_poll(tmp_path, earlier)

    assert read_polls(tmp_path) == [earlier, later]


def test_one_compact_line_per_poll(tmp_path):
    append_poll(tmp_path, _record("2026-12-07T20:13:00+00:00", espn=FeedPoll(error="timeout")))

    assert (tmp_path / POLL_LOG).read_text() == (
        '{"at":"2026-12-07T20:13:00+00:00","feeds":{"espn":{"error":"timeout"}},"index":{}}\n'
    )


def test_saturated_when_every_listed_item_was_new():
    assert FeedPoll(fetched=5, new=5).saturated
    assert not FeedPoll(fetched=5, new=4).saturated
    assert not FeedPoll(fetched=0, new=0).saturated
    assert not FeedPoll(error="timeout").saturated
