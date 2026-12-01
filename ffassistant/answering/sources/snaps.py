"""Per-game snap shares keyed by gsis_id (snap counts are PFR-keyed, so joined through load_players)."""

from __future__ import annotations

import polars as pl

from ffassistant.clients.nflreadpy_client import load_players, load_snap_counts


def snap_pcts(season: int) -> pl.DataFrame:
    """REG games: gsis_id, week, offense_pct, defense_pct (fractions); players without a gsis_id drop."""
    ids = load_players().select("gsis_id", "pfr_id").drop_nulls()
    return (
        load_snap_counts(season)
        .filter(pl.col("game_type") == "REG")
        .join(ids, left_on="pfr_player_id", right_on="pfr_id", how="inner")
        .select("gsis_id", "week", "offense_pct", "defense_pct")
    )
