"""The poll log (data/news/ingest.jsonl): one PollRecord per poll, appended as it finishes."""

from __future__ import annotations

from pathlib import Path

from ffassistant.ingest.models import PollRecord

POLL_LOG = "ingest.jsonl"


def append_poll(news_dir: Path, record: PollRecord) -> None:
    news_dir.mkdir(parents=True, exist_ok=True)
    with (news_dir / POLL_LOG).open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json(exclude_defaults=True) + "\n")


def read_polls(news_dir: Path) -> list[PollRecord]:
    """Every recorded poll, oldest first; none when the log doesn't exist yet."""
    path = news_dir / POLL_LOG
    if not path.exists():
        return []
    records = [PollRecord.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return sorted(records, key=lambda r: r.at)
