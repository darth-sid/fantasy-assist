"""This season's reality around a player: their offense's and the opponent defense's starters with usage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import polars as pl

from ffassistant.answering.models import ResolvedContext, SourceResult
from ffassistant.answering.sources.snaps import snap_pcts
from ffassistant.clients.nflreadpy_client import load_depth_charts, load_injuries, load_player_stats

# Offensive depth chart slots shown, as (pos_abb, rank); WR ranks run across all receivers.
_OFFENSE_SLOTS = [
    ("QB", 1), ("RB", 1), ("RB", 2), ("WR", 1), ("WR", 2), ("WR", 3), ("TE", 1),
    ("LT", 1), ("LG", 1), ("C", 1), ("RG", 1), ("RT", 1),
]
_LINE = {"LT", "LG", "C", "RG", "RT"}
_SKILL = {"QB", "RB", "WR", "TE"}
_OFFENSE_POSITIONS = _SKILL | _LINE
# Per-game rates shown per position group: (stat key, label, is a share).
_RATES = {
    "WR": [("target_share", "target share", True), ("targets", "targets/g", False)],
    "TE": [("target_share", "target share", True), ("targets", "targets/g", False)],
    "RB": [("carries", "carries/g", False), ("targets", "targets/g", False)],
    "QB": [],
    "OL": [],
    "DEF": [],
}
_DEFENSE_TOTALS = [
    ("def_sacks", "sacks"),
    ("def_qb_hits", "QB hits"),
    ("def_interceptions", "INT"),
    ("def_pass_defended", "PD"),
]
_STAT_KEYS = ["fantasy_points", "fantasy_points_ppr", "targets", "target_share", "carries"] + [
    key for key, _ in _DEFENSE_TOTALS
]


@dataclass
class Rate:
    """A per-game rate over the season and over the last 3 games (None when there were none)."""

    label: str
    season: float
    last3: float
    share: bool  # a fraction shown as a percentage


@dataclass
class Usage:
    """A player's season so far: games, points per game, usage rates, and defensive totals."""

    games: int
    points_pg: tuple[float, float] | None = None  # (standard, PPR); None for defenders
    rates: list[Rate] = field(default_factory=list)
    totals: list[tuple[str, float]] = field(default_factory=list)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(games: list[dict], group: str) -> Usage:
    """Usage from per-game dicts in week order. group: QB / RB / WR / TE, OL for linemen, or DEF.
    A stat no game has is left out; otherwise a game missing it counts as 0, except snap_pct,
    which is averaged over the games that have it."""
    if not games:
        return Usage(games=0)
    usage = Usage(games=len(games))
    if group in _SKILL:
        usage.points_pg = (
            _mean([g.get("fantasy_points") or 0 for g in games]),
            _mean([g.get("fantasy_points_ppr") or 0 for g in games]),
        )
    for key, label, share in _RATES[group]:
        if not any(key in g for g in games):
            continue
        values = [g.get(key) or 0 for g in games]
        usage.rates.append(Rate(label, _mean(values), _mean(values[-3:]), share))
    snaps = [g["snap_pct"] for g in games if g.get("snap_pct") is not None]
    if snaps:
        usage.rates.append(Rate("snaps", _mean(snaps), _mean(snaps[-3:]), True))
    if group == "DEF":
        usage.totals = [(label, sum(g.get(key) or 0 for g in games)) for key, label in _DEFENSE_TOTALS]
    return usage


@dataclass
class TeamPlayer:
    slot: str  # e.g. WR2, RB1, LT, LDE
    name: str
    usage: Usage
    injury: str | None  # this week's designation, e.g. "Questionable (Hamstring)"


@dataclass
class TeamUnit:
    team: str
    depth_as_of: str | None  # the depth chart snapshot used; None if none came before the cutoff
    players: list[TeamPlayer]


@dataclass
class TeamContextData:
    week: int  # stats cover REG weeks before this
    subject_slot: str | None  # the player's own depth chart slot, e.g. WR1
    offense: TeamUnit
    defense: TeamUnit


def _snapshot(depth: pl.DataFrame, team: str, cutoff: datetime) -> tuple[pl.DataFrame, str | None]:
    # Snapshots are ISO UTC strings ending in Z, so the cutoff compares as text in the same form.
    before = cutoff.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    team_rows = depth.filter((pl.col("team") == team) & (pl.col("dt") < before))
    if team_rows.is_empty():
        return team_rows, None
    latest = team_rows["dt"].max()
    return team_rows.filter(pl.col("dt") == latest), latest[:10]


def _slot_name(pos: str, rank: int) -> str:
    # Linemen have one starter per spot, so LT rather than LT1.
    return pos if pos in _LINE else f"{pos}{rank}"


def _offense_slots(rows: pl.DataFrame) -> list[tuple[str, str, str, str]]:
    """(slot, group, gsis_id, name) for each shown offensive slot that's filled."""
    offense = rows.filter(pl.col("pos_abb").is_in(_OFFENSE_POSITIONS)).sort("pos_rank")
    slots = []
    for pos, rank in _OFFENSE_SLOTS:
        match = offense.filter((pl.col("pos_abb") == pos) & (pl.col("pos_rank") == rank))
        if not match.is_empty():
            row = match.row(0, named=True)
            group = "OL" if pos in _LINE else pos
            slots.append((_slot_name(pos, rank), group, row["gsis_id"], row["player_name"]))
    return slots


def _defense_slots(rows: pl.DataFrame) -> list[tuple[str, str, str]]:
    """(slot, gsis_id, name) for the starter at each position of the base defense, plus the nickel back."""
    defense = rows.filter(pl.col("pos_grp").str.starts_with("Base") & (pl.col("pos_rank") == 1))
    return [(r["pos_abb"], r["gsis_id"], r["player_name"]) for r in defense.sort("pos_slot").to_dicts()]


def _games(stats: pl.DataFrame, snaps: pl.DataFrame, gsis_id: str, snap_col: str) -> list[dict]:
    """Per-game dicts in week order for every game with a stat row or snaps on that side."""
    by_week: dict[int, dict] = {}
    for row in stats.filter(pl.col("player_id") == gsis_id).to_dicts():
        by_week[row["week"]] = {key: row.get(key) for key in _STAT_KEYS}
    for row in snaps.filter(pl.col("gsis_id") == gsis_id).to_dicts():
        if row[snap_col]:
            by_week.setdefault(row["week"], {})["snap_pct"] = row[snap_col]
    return [by_week[week] for week in sorted(by_week)]


def _injury_text(injuries: pl.DataFrame, gsis_id: str) -> str | None:
    rows = injuries.filter(pl.col("gsis_id") == gsis_id)
    if rows.is_empty() or rows["report_status"][0] is None:
        return None
    status, injury = rows["report_status"][0], rows["report_primary_injury"][0]
    return f"{status} ({injury})" if injury else status


def _player(
    slot: str, gsis_id: str, name: str, group: str, snap_col: str,
    stats: pl.DataFrame, snaps: pl.DataFrame, injuries: pl.DataFrame,
) -> TeamPlayer:
    usage = summarize(_games(stats, snaps, gsis_id, snap_col), group)
    return TeamPlayer(slot=slot, name=name, usage=usage, injury=_injury_text(injuries, gsis_id))


def team_context(ctx: ResolvedContext, opponent: str, cutoff: datetime) -> SourceResult[TeamContextData]:
    """The player's offense (QB1, RB1-2, WR1-3, TE1, the line, the player left out) and the opponent's base defense
    starters, from the last depth chart before cutoff, with REG stats and snaps before ctx.week."""
    source = "team_context"
    as_of = f"Week {ctx.week}"
    try:
        depth = load_depth_charts(ctx.season)
        stats = load_player_stats(ctx.season, summary_level="week").filter(
            (pl.col("season_type") == "REG") & (pl.col("week") < ctx.week)
        )
        snaps = snap_pcts(ctx.season).filter(pl.col("week") < ctx.week)
        injuries = load_injuries(ctx.season).filter(
            (pl.col("week") == ctx.week) & pl.col("team").is_in([ctx.team, opponent])
        )

        own_rows, own_day = _snapshot(depth, ctx.team, cutoff)
        opp_rows, opp_day = _snapshot(depth, opponent, cutoff)
        own_slots = _offense_slots(own_rows)
        subject = own_rows.filter(
            (pl.col("gsis_id") == ctx.player_id) & pl.col("pos_abb").is_in(_OFFENSE_POSITIONS)
        )
        subject_slot = (
            _slot_name(subject["pos_abb"][0], subject["pos_rank"][0]) if not subject.is_empty() else None
        )

        data = TeamContextData(
            week=ctx.week,
            subject_slot=subject_slot,
            offense=TeamUnit(ctx.team, own_day, [
                _player(slot, gsis_id, name, group, "offense_pct", stats, snaps, injuries)
                for slot, group, gsis_id, name in own_slots
                if gsis_id != ctx.player_id
            ]),
            defense=TeamUnit(opponent, opp_day, [
                _player(slot, gsis_id, name, "DEF", "defense_pct", stats, snaps, injuries)
                for slot, gsis_id, name in _defense_slots(opp_rows)
            ]),
        )
        return SourceResult(source=source, status="ok", as_of=as_of, data=data)

    except Exception as exc:
        return SourceResult(source=source, status="error", as_of=as_of, error=f"{type(exc).__name__}: {exc}")
