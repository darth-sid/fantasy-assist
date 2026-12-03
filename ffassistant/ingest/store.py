"""The only reader and writer of the news database (data/news/news.db): items, their tags,
and their embedding vectors."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ffassistant.ingest.models import NewsItem, NewsTags

DB_FILE = "news.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    doc_id        TEXT PRIMARY KEY,
    url           TEXT NOT NULL,
    source        TEXT NOT NULL,
    title         TEXT NOT NULL,
    summary       TEXT NOT NULL,
    published_at  TEXT NOT NULL,
    fetched_at    TEXT NOT NULL,
    raw           TEXT NOT NULL,
    tagged        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS tags (
    doc_id  TEXT NOT NULL REFERENCES items(doc_id),
    kind    TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (doc_id, kind, value)
);
CREATE TABLE IF NOT EXISTS embeddings (
    doc_id  TEXT NOT NULL REFERENCES items(doc_id),
    model   TEXT NOT NULL,
    vector  BLOB NOT NULL,
    PRIMARY KEY (doc_id, model)
);
CREATE INDEX IF NOT EXISTS items_published ON items(published_at);
CREATE INDEX IF NOT EXISTS tags_lookup ON tags(kind, value);
"""

_ITEM_COLUMNS = "doc_id, url, source, title, summary, published_at, fetched_at, raw"


def _utc(moment: datetime) -> str:
    # Stored timestamps are ISO 8601 UTC with second precision, so they order as strings; a
    # bound with microseconds still compares correctly ("...:00+00:00" < "...:00.5+00:00").
    return moment.astimezone(timezone.utc).isoformat()


def _item(row: sqlite3.Row) -> NewsItem:
    return NewsItem(**{**dict(row), "raw": json.loads(row["raw"])})


class NewsStore:
    """The news database in news_dir: stored items, their player and team tags, and queries
    over both. Created on first use."""

    def __init__(self, news_dir: Path):
        news_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(news_dir / DB_FILE)
        self._db.row_factory = sqlite3.Row
        # WAL lets a poll write while an answer reads.
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> NewsStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def add_items(self, items: Iterable[NewsItem]) -> int:
        """Stores items whose doc_id isn't stored yet; returns how many were new."""
        rows = [
            (i.doc_id, i.url, i.source, i.title, i.summary, i.published_at, i.fetched_at, json.dumps(i.raw))
            for i in items
        ]
        with self._db:
            before = self._db.total_changes
            self._db.executemany(
                f"INSERT OR IGNORE INTO items ({_ITEM_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
            return self._db.total_changes - before

    def items(
        self,
        *,
        doc_ids: Iterable[str] | None = None,
        player: str | None = None,
        team: str | None = None,
        tagged: bool | None = None,
        unembedded: str | None = None,
        published_from: datetime | None = None,
        published_before: datetime | None = None,
        fetched_before: datetime | None = None,
    ) -> list[NewsItem]:
        """Stored items matching every given filter, newest published first (ties in insertion order).
        player/team: tagged with it; tagged: tagger has run; unembedded: no vector for that model yet."""
        where, params = [], []
        if doc_ids is not None:
            ids = list(doc_ids)
            where.append(f"doc_id IN ({', '.join('?' * len(ids))})")
            params += ids
        for kind, value in (("player", player), ("team", team)):
            if value is not None:
                where.append("doc_id IN (SELECT doc_id FROM tags WHERE kind = ? AND value = ?)")
                params += [kind, value]
        if tagged is not None:
            where.append("tagged = ?")
            params.append(int(tagged))
        if unembedded is not None:
            where.append("doc_id NOT IN (SELECT doc_id FROM embeddings WHERE model = ?)")
            params.append(unembedded)
        for clause, moment in (
            ("published_at >= ?", published_from),
            ("published_at < ?", published_before),
            ("fetched_at < ?", fetched_before),
        ):
            if moment is not None:
                where.append(clause)
                params.append(_utc(moment))
        sql = f"SELECT {_ITEM_COLUMNS} FROM items"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY published_at DESC, rowid"
        return [_item(row) for row in self._db.execute(sql, params)]

    def tags(self, doc_ids: Iterable[str] | None = None) -> list[NewsTags]:
        """Tags of the given tagged items (all tagged items if None), in insertion order."""
        scope, params = "", []
        if doc_ids is not None:
            ids = list(doc_ids)
            scope = f" AND doc_id IN ({', '.join('?' * len(ids))})"
            params = ids
        found = {
            row["doc_id"]: NewsTags(doc_id=row["doc_id"], player_ids=[], teams=[], positions=[])
            for row in self._db.execute(
                f"SELECT doc_id FROM items WHERE tagged = 1{scope} ORDER BY rowid", params
            )
        }
        rows = self._db.execute(
            f"SELECT doc_id, kind, value FROM tags WHERE doc_id IN "
            f"(SELECT doc_id FROM items WHERE tagged = 1{scope}) ORDER BY value",
            params,
        )
        for row in rows:
            entry = found[row["doc_id"]]
            {"player": entry.player_ids, "team": entry.teams, "position": entry.positions}[row["kind"]].append(
                row["value"]
            )
        return list(found.values())

    def set_tags(self, tags: Iterable[NewsTags]) -> None:
        """Replaces each given item's tags and marks it tagged."""
        with self._db:
            self._write_tags(tags)

    def replace_tags(self, tags: Iterable[NewsTags]) -> None:
        """Clears every item's tags and tagged mark, then writes these, in one transaction so a
        failed rebuild leaves the old tags in place."""
        with self._db:
            self._db.execute("DELETE FROM tags")
            self._db.execute("UPDATE items SET tagged = 0")
            self._write_tags(tags)

    def set_vectors(self, model: str, vectors: dict[str, np.ndarray]) -> None:
        """Stores (or replaces) each item's vector for model, as float32."""
        rows = [(doc_id, model, np.asarray(v, dtype=np.float32).tobytes()) for doc_id, v in vectors.items()]
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings (doc_id, model, vector) VALUES (?, ?, ?)", rows
            )

    def vectors(self, model: str, doc_ids: Iterable[str]) -> dict[str, np.ndarray]:
        """The stored vectors for model among doc_ids; items with none are left out."""
        ids = list(doc_ids)
        rows = self._db.execute(
            f"SELECT doc_id, vector FROM embeddings WHERE model = ? "
            f"AND doc_id IN ({', '.join('?' * len(ids))})",
            [model, *ids],
        )
        return {row["doc_id"]: np.frombuffer(row["vector"], dtype=np.float32) for row in rows}

    def _write_tags(self, tags: Iterable[NewsTags]) -> None:
        for entry in tags:
            self._db.execute("DELETE FROM tags WHERE doc_id = ?", (entry.doc_id,))
            self._db.executemany(
                "INSERT INTO tags (doc_id, kind, value) VALUES (?, ?, ?)",
                [(entry.doc_id, "player", p) for p in entry.player_ids]
                + [(entry.doc_id, "team", t) for t in entry.teams]
                + [(entry.doc_id, "position", p) for p in entry.positions],
            )
            self._db.execute("UPDATE items SET tagged = 1 WHERE doc_id = ?", (entry.doc_id,))
