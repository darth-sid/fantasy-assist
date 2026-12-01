"""All raw nflreadpy access; each loader returns a Polars DataFrame for one season."""

from __future__ import annotations

from typing import Literal

import nflreadpy
import polars as pl


def load_player_stats(
    season: int, summary_level: Literal["week", "reg", "post", "reg+post"] = "week"
) -> pl.DataFrame:
    return nflreadpy.load_player_stats(seasons=season, summary_level=summary_level)


def load_rosters(season: int) -> pl.DataFrame:
    return nflreadpy.load_rosters(seasons=season)


def load_schedules(season: int) -> pl.DataFrame:
    return nflreadpy.load_schedules(seasons=season)


def load_teams() -> pl.DataFrame:
    return nflreadpy.load_teams()


def load_injuries(season: int) -> pl.DataFrame:
    return nflreadpy.load_injuries(seasons=season)


def load_depth_charts(season: int) -> pl.DataFrame:
    return nflreadpy.load_depth_charts(seasons=season)


def load_snap_counts(season: int) -> pl.DataFrame:
    return nflreadpy.load_snap_counts(seasons=season)


def load_players() -> pl.DataFrame:
    """Every player across seasons, with their ids in each source (gsis_id, pfr_id, ...)."""
    return nflreadpy.load_players()


def get_current_week() -> int:
    """The earliest week of the season with an unplayed game."""
    # Schedule-based; use_date=True assumes a first-Thursday-of-September kickoff and is wrong for 2026.
    return nflreadpy.get_current_week()
