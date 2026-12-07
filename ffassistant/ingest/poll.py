import calendar
import hashlib
import html
import logging
import re
from datetime import datetime, timezone

import feedparser

from ffassistant.clients.rss_client import fetch_feed
from ffassistant.config import Config
from ffassistant.ingest.store import NewsStore
from ffassistant.ingest.index import index
from ffassistant.ingest.models import FeedPoll, IndexRun, NewsItem, PollRecord
from ffassistant.ingest.overrides import DATE_PARSERS, ID_KEYS, default_id_key
from ffassistant.ingest.poll_log import append_poll

log = logging.getLogger(__name__)

_TAG = re.compile(r"<[^>]+>")


def _plain_text(text: str) -> str:
    return " ".join(html.unescape(_TAG.sub(" ", text)).split())


def _normalize_url(url: str) -> str:
    return url.strip().split("#", 1)[0]


def _doc_id(source: str, url: str, raw_date: str | None) -> str:
    key = ID_KEYS.get(source, default_id_key)(url, raw_date)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _published_at(source: str, entry) -> datetime | None:
    raw_date = entry.get("published")
    parse_date = DATE_PARSERS.get(source)
    if parse_date and raw_date:
        try:
            return parse_date(raw_date).astimezone(timezone.utc)
        except (ValueError, KeyError):
            return None
    if entry.get("published_parsed"):
        return datetime.fromtimestamp(calendar.timegm(entry.published_parsed), timezone.utc)
    return None


def _build_item(source: str, entry, fetched_at: datetime) -> NewsItem | None:
    link = entry.get("link")
    if not link or not link.strip():
        return None
    url = _normalize_url(link)
    published = _published_at(source, entry) or fetched_at
    return NewsItem(
        doc_id=_doc_id(source, url, entry.get("published")),
        url=url,
        source=source,
        title=_plain_text(entry.get("title", "")),
        summary=_plain_text(entry.get("summary", "")),
        published_at=published.isoformat(timespec="seconds"),
        fetched_at=fetched_at.isoformat(timespec="seconds"),
        raw={k: entry.get(k) for k in ("title", "summary", "link", "published")},
    )


def _poll_feed(
    store: NewsStore, source: str, url: str, fetched_at: datetime
) -> tuple[int, int]:
    parsed = feedparser.parse(fetch_feed(url))
    if not parsed.entries:
        log.warning("%s: feed returned no entries", source)
    elif parsed.bozo:
        log.warning("%s: malformed feed, using parsed entries (%s)", source, parsed.bozo_exception)

    items = [item for entry in parsed.entries if (item := _build_item(source, entry, fetched_at))]
    # The store skips doc_ids it already has, so repeats within this poll and across polls count once.
    return len(parsed.entries), store.add_items(items)


def poll(cfg: Config) -> int:
    """Polls every feed once, appends its record to the poll log, and returns the process exit code."""
    feeds = cfg.ingest.feeds
    fetched_at = datetime.now(timezone.utc)
    at = fetched_at.isoformat(timespec="seconds")
    print(f"[{at}]")
    results: dict[str, FeedPoll] = {}
    with NewsStore(cfg.news_dir) as store:
        for source, url in feeds.items():
            try:
                fetched, new = _poll_feed(store, source, url, fetched_at)
                results[source] = FeedPoll(fetched=fetched, new=new)
                print(f"{source}: {fetched} fetched, {new} new")
            except Exception as e:
                results[source] = FeedPoll(error=str(e))
                print(f"{source}: error: {e}")
    try:
        tagged, embedded = index(cfg)
        index_run = IndexRun(tagged=tagged, embedded=embedded)
        print(f"index: tagged {tagged} items, embedded {embedded}")
    except Exception as e:
        # Untagged items are picked up by the next successful catch-up.
        index_run = IndexRun(error=str(e))
        print(f"index: error: {e}")
    append_poll(cfg.news_dir, PollRecord(at=at, feeds=results, index=index_run))
    return 1 if all(r.error is not None for r in results.values()) else 0
