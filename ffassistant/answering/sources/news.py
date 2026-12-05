from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from ffassistant.answering.models import ResolvedContext, SourceResult
from ffassistant.answering.ranking import (
    BM25Ranker,
    DenseRanker,
    HybridRanker,
    Query,
    RankDoc,
    Ranker,
    RecencyRanker,
)
from ffassistant.clients.embedding_client import get_embedder
from ffassistant.clients.nflreadpy_client import load_teams
from ffassistant.config import Config, NewsConfig
from ffassistant.ingest.models import NewsItem
from ffassistant.ingest.store import NewsStore

@dataclass
class NewsEntry:
    doc_id: str
    source: str
    published_at: str
    title: str
    summary: str
    url: str
    score: float | None = None  # ranker score (a timestamp for the player bucket); None when rebuilt


@dataclass
class NewsData:
    cutoff: str
    player: list[NewsEntry]
    team: list[NewsEntry]
    opponent: list[NewsEntry]


def _clean_summary(item: NewsItem, max_chars: int) -> str:
    summary = item.body
    if len(summary) > max_chars:
        return summary[:max_chars] + "..."
    return summary


def news_entry(item: NewsItem, max_chars: int, score: float | None = None) -> NewsEntry:
    """The rendered form of a stored item: cleaned, truncated summary plus the ranker score."""
    return NewsEntry(
        doc_id=item.doc_id,
        source=item.source,
        published_at=item.published_at,
        title=item.title,
        summary=_clean_summary(item, max_chars),
        url=item.url,
        score=score,
    )


def team_names() -> dict[str, str]:
    """Team abbreviation -> full name (CIN -> Cincinnati Bengals); abbreviations are unique."""
    teams = load_teams()
    return dict(zip(teams["team_abbr"], teams["team_name"]))


def _team_label(abbr: str, names: dict[str, str]) -> str:
    # Both forms, so a query matches news that says "Bengals" or "Cincinnati" as well as "CIN".
    return f"{names[abbr]} ({abbr})" if abbr in names else abbr


def _query(ctx: ResolvedContext, opponent: str, bucket: str, names: dict[str, str]) -> Query:
    return Query(
        bucket=bucket,
        player=ctx.player_name,
        team=_team_label(ctx.team, names),
        opponent=_team_label(opponent, names),
    )


def _published(item: NewsItem) -> datetime:
    return datetime.fromisoformat(item.published_at)


def _rank_bucket(
    ranker: Ranker, query: Query, candidates: list[NewsItem], top_k: int, max_chars: int
) -> list[NewsEntry]:
    by_id = {item.doc_id: item for item in candidates}
    candidate_docs = [doc for doc in ranker.corpus if doc.doc_id in by_id]
    ranked = ranker.top_k(query, candidate_docs, top_k)
    selected = [news_entry(by_id[doc.doc_id], max_chars, score) for doc, score in ranked]
    return sorted(selected, key=lambda entry: entry.published_at, reverse=True)


def _build_ranker(
    spec: str | dict[str, float], corpus: list[RankDoc], store: NewsStore, news_cfg: NewsConfig
) -> Ranker:
    """The ranker news.ranker names, or, for a dict, a HybridRanker over the rankers it names."""
    if isinstance(spec, dict):
        parts = [(_build_ranker(name, corpus, store, news_cfg), weight) for name, weight in spec.items()]
        return HybridRanker(corpus, parts, news_cfg.rrf_k)
    match spec:
        case "recency":
            return RecencyRanker(corpus)
        case "bm25":
            return BM25Ranker(corpus, news_cfg)
        case "dense":
            model = news_cfg.embedding_model
            vectors = store.vectors(model, [doc.doc_id for doc in corpus])
            return DenseRanker(corpus, vectors, get_embedder(model, news_cfg.embedding_cache_dir), news_cfg)
        case _:
            raise ValueError(f"unknown news ranker: {spec!r}")


def news(
    ctx: ResolvedContext,
    opponent: str,
    cutoff: datetime,
    cfg: Config,
    fetched_before: datetime | None = None,
) -> SourceResult[NewsData]:
    source = "news"
    as_of = cutoff.isoformat(timespec="seconds")
    news_cfg, max_chars = cfg.news, cfg.news.max_summary_chars

    try:
        # fetched_before pins the corpus to what had been collected by then, e.g. for repeatable evals.
        window = dict(
            published_from=cutoff - timedelta(days=news_cfg.lookback_days),
            published_before=cutoff,
            fetched_before=fetched_before,
        )
        names = team_names()
        with NewsStore(cfg.news_dir) as store:
            # Each item lands in the first bucket it qualifies for: player, then team, then opponent.
            buckets: dict[str, list[NewsItem]] = {}
            seen: set[str] = set()
            for bucket, filters in (
                ("player", {"player": ctx.player_id}),
                ("team", {"team": ctx.team}),
                ("opponent", {"team": opponent}),
            ):
                buckets[bucket] = [i for i in store.items(**filters, **window) if i.doc_id not in seen]
                seen |= {i.doc_id for i in buckets[bucket]}
            if not seen:
                return SourceResult(source=source, status="empty", as_of=as_of)

            # Term weights come from every tagged item in the window, not just one bucket's candidates.
            tagged = store.items(tagged=True, **window)
            # Position terms let a query tell a cornerback's news from a receiver's; most items never say.
            terms = {t.doc_id: t.position_text for t in store.tags([item.doc_id for item in tagged])}
            corpus = [
                RankDoc(
                    item.doc_id,
                    f"{item.title} {_clean_summary(item, max_chars)} {terms.get(item.doc_id, '')}".rstrip(),
                    _published(item),
                )
                for item in tagged
            ]
            # Built once per request (any index once) and used for both buckets.
            ranker = _build_ranker(news_cfg.ranker, corpus, store, news_cfg)

        team_query = _query(ctx, opponent, "team", names)
        opponent_query = _query(ctx, opponent, "opponent", names)

        return SourceResult(
            source=source,
            status="ok",
            as_of=as_of,
            data=NewsData(
                cutoff=as_of,
                # The player's own news is always newest first, whatever news.ranker says.
                player=_rank_bucket(
                    RecencyRanker(corpus), _query(ctx, opponent, "player", names), buckets["player"],
                    news_cfg.top_k, max_chars,
                ),
                team=_rank_bucket(ranker, team_query, buckets["team"], news_cfg.team_top_k, max_chars),
                opponent=_rank_bucket(
                    ranker, opponent_query, buckets["opponent"], news_cfg.opponent_top_k, max_chars
                ),
            ),
        )

    except Exception as exc:
        return SourceResult(
            source=source,
            status="error",
            as_of=as_of,
            error=f"{type(exc).__name__}: {exc}",
        )
