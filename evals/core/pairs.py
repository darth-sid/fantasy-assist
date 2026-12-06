"""One sample's news under each config as a flat list, retrieved live or rebuilt from doc_ids, plus the
roster context (starters and usage) every judge sees."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from evals.core.models import EvalSample, Side
from evals.core.tui import Prompt
from ffassistant.answering.context import render_team_context
from ffassistant.answering.models import ResolvedContext, SourceResult
from ffassistant.answering.player_context import player_context
from ffassistant.answering.sources.news import NewsData, NewsEntry, news, news_entry
from ffassistant.answering.sources.schedule import news_cutoff, schedule, target_week
from ffassistant.answering.sources.team_context import team_context
from ffassistant.config import Config
from ffassistant.ingest.store import NewsStore
from ffassistant.resolution.models import ValidPlayer


@dataclass
class Retrieval:
    """Every config's news for one sample, by config name, plus the player header and roster context."""

    sample: EvalSample
    team: str
    opponent: str
    cutoff: datetime
    lists: dict[str, list[NewsEntry]]
    roster_lines: list[str] = field(default_factory=list)  # starters and usage, as the answer sees them

    @property
    def identical(self) -> bool:
        """Every config retrieved the same items in the same order."""
        return len({tuple(doc_ids(entries)) for entries in self.lists.values()}) == 1

    def union(self) -> list[NewsEntry]:
        """Every config's items, each once, in config then retrieved order."""
        return list({e.doc_id: e for entries in self.lists.values() for e in entries}.values())


def doc_ids(entries: list[NewsEntry]) -> list[str]:
    return [entry.doc_id for entry in entries]


def _context(sample: EvalSample, cfg: Config) -> tuple[ResolvedContext, str, datetime] | None:
    valid = ValidPlayer(
        mention=sample.full_name,
        player_id=sample.gsis_id,
        full_name=sample.full_name,
        position=sample.position,
    )
    ctx = player_context(valid, sample.season, sample.week, cfg.default_scoring_format)
    sched = schedule(ctx)
    cutoff = news_cutoff(sched, sample.week, datetime.fromisoformat(sample.as_of))
    if cutoff is None:
        return None
    opponent = target_week(sched, sample.week).opponent
    return ctx, opponent, cutoff


def _roster_lines(ctx: ResolvedContext, opponent: str, cutoff: datetime) -> list[str]:
    grounding = team_context(ctx, opponent, cutoff)
    if grounding.status == "error":
        return [f"Team context failed to load: {grounding.error}"]
    return render_team_context(grounding.data, ctx.player_name, ctx.scoring_format)


def _flat(result: SourceResult[NewsData]) -> list[NewsEntry]:
    # Buckets are a retrieval design choice; eval judges one list, in retrieved order.
    if result.status != "ok":
        return []
    return [*result.data.player, *result.data.team, *result.data.opponent]


def retrieve(sample: EvalSample, cfgs: dict[str, Config]) -> Retrieval | None:
    """Runs news() under every config, frozen at the sample's as_of.
    None, with a printed reason, on a bye, no schedule, or a news error."""
    context = _context(sample, next(iter(cfgs.values())))
    if context is None:
        print(f"skipped {sample.full_name}: bye or schedule unavailable")
        return None
    ctx, opponent, cutoff = context
    as_of = datetime.fromisoformat(sample.as_of)
    results = {name: news(ctx, opponent, cutoff, cfg, fetched_before=as_of) for name, cfg in cfgs.items()}
    errors = [r.error for r in results.values() if r.status == "error"]
    if errors:
        print(f"skipped {sample.full_name}: news failed to load: {errors[0]}")
        return None
    lists = {name: _flat(result) for name, result in results.items()}
    return Retrieval(sample, ctx.team, opponent, cutoff, lists, _roster_lines(ctx, opponent, cutoff))


def rebuild(sample: EvalSample, lists: dict[str, list[str]], cfg: Config) -> Retrieval | None:
    """The retrieval exactly as judged, from recorded doc_ids; None, with a reason, if any is gone."""
    context = _context(sample, cfg)
    if context is None:
        print(f"skipped {sample.full_name}: bye or schedule unavailable")
        return None
    ctx, opponent, cutoff = context
    wanted = {doc_id for ids in lists.values() for doc_id in ids}
    with NewsStore(cfg.news_dir) as store:
        items = {item.doc_id: item for item in store.items(doc_ids=wanted)}
    if wanted - items.keys():
        print(f"skipped {sample.full_name}: a recorded item is missing from the news store")
        return None
    entries = {
        name: [news_entry(items[doc_id], cfg.news.max_summary_chars) for doc_id in ids]
        for name, ids in lists.items()
    }
    return Retrieval(sample, ctx.team, opponent, cutoff, entries, _roster_lines(ctx, opponent, cutoff))


def _side_lines(label: str, entries: list[NewsEntry]) -> list[str]:
    lines = [f"--- {label} ---"]
    for entry in entries:
        text = f"{entry.title}. {entry.summary}" if entry.summary else entry.title
        lines.append(f"  - {entry.published_at[:10]} {entry.source}: {text}")
    if not entries:
        lines.append("  - none")
    return lines


def render_lists(retrieval: Retrieval, order: list[str], labels: list[str]) -> str:
    """The text a judge sees for several lists: the player header, the items every list has (once),
    then each list's other items under its label (no config names)."""
    shown = [retrieval.lists[name] for name in order]
    shared_ids = set.intersection(*(set(doc_ids(entries)) for entries in shown))
    # Shared items in a fixed order, so the block reads the same whichever config goes first.
    shared = sorted(
        (e for e in shown[0] if e.doc_id in shared_ids), key=lambda e: e.published_at, reverse=True
    )
    sample = retrieval.sample
    header = (
        f"{sample.full_name} ({retrieval.team} {sample.position}), Week {sample.week} "
        f"vs {retrieval.opponent}, news before {retrieval.cutoff:%Y-%m-%d %H:%M} UTC"
    )
    lines = [header, "", *_side_lines("IN BOTH LISTS" if len(order) == 2 else "IN EVERY LIST", shared)]
    for label, entries in zip(labels, shown):
        lines += ["", *_side_lines(label, [e for e in entries if e.doc_id not in shared_ids])]
    return "\n".join(lines)


def render_pair(retrieval: Retrieval, first: Side) -> str:
    """Configs a and b as FIRST and SECOND, first as given: the human blind comparison's view."""
    return render_lists(retrieval, [first, other(first)], ["FIRST", "SECOND"])


def render_items(retrieval: Retrieval, shown: list[NewsEntry]) -> str:
    """Items as the LLM judge sees them: the player header, the roster context, then the items
    numbered, without dates or sides."""
    sample = retrieval.sample
    lines = [
        f"{sample.full_name} ({retrieval.team} {sample.position}), Week {sample.week} vs {retrieval.opponent}",
        "",
        *retrieval.roster_lines,
        *([""] if retrieval.roster_lines else []),
    ]
    for i, entry in enumerate(shown, 1):
        text = f"{entry.title}. {entry.summary}" if entry.summary else entry.title
        lines.append(f"{i}. {entry.source}: {text}")
    return "\n".join(lines)


def other(side: Side) -> Side:
    return "b" if side == "a" else "a"


# A blind pick between the two lists; winner() maps the answer back to a config.
PICK = Prompt(
    keys={"left": "first", "right": "second", "up": "tie", "down": "tie", "q": "quit"},
    help="← first better   → second better   ↑/↓ tie   q quit",
)


def winner(choice: str, first: Side) -> str:
    """Maps a first / second / tie choice back to config a, b, or tie."""
    return {"first": first, "second": other(first), "tie": "tie"}[choice]


def check_seasons(samples: list[EvalSample], *cfgs: Config) -> None:
    """Raises if any sample's season differs from a config's."""
    for cfg in cfgs:
        mismatched = {s.season for s in samples} - {cfg.season}
        if mismatched:
            raise ValueError(f"sample seasons {sorted(mismatched)} don't match config season {cfg.season}")
