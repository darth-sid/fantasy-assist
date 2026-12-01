from datetime import datetime, timezone

import polars as pl
import pytest

import ffassistant.answering.sources.team_context as team_context_module
from ffassistant.answering.context import render_team_context, usage_text
from ffassistant.answering.models import ResolvedContext
from ffassistant.answering.sources.team_context import summarize, team_context

CTX = ResolvedContext(
    player_id="qb", player_name="Joe Burrow", team="CIN", position="QB",
    roster_status="ACT", season=2026, week=6, scoring_format="PPR",
)
CUTOFF = datetime(2026, 10, 12, 17, 0, tzinfo=timezone.utc)
OFFENSE = "3WR 1TE"
DEFENSE = "Base 4-3 D"


def _depth_row(dt, team, gsis_id, pos_abb, rank, grp=OFFENSE, slot=1):
    return {
        "dt": dt, "team": team, "player_name": f"Name {gsis_id}", "gsis_id": gsis_id,
        "pos_grp": grp, "pos_abb": pos_abb, "pos_slot": slot, "pos_rank": rank,
    }


def _depth() -> pl.DataFrame:
    day = "2026-10-10T07:00:00Z"
    rows = [
        _depth_row(day, "CIN", "qb", "QB", 1),
        _depth_row(day, "CIN", "qb2", "QB", 2),
        _depth_row(day, "CIN", "rb1", "RB", 1),
        _depth_row(day, "CIN", "rb2", "RB", 2),
        _depth_row(day, "CIN", "rb3", "RB", 3),
        _depth_row(day, "CIN", "wr1", "WR", 1),
        _depth_row(day, "CIN", "wr2", "WR", 2),
        _depth_row(day, "CIN", "wr3", "WR", 3),
        _depth_row(day, "CIN", "wr4", "WR", 4),
        _depth_row(day, "CIN", "te1", "TE", 1),
        _depth_row(day, "CIN", "lt", "LT", 1),
        _depth_row(day, "CIN", "lt2", "LT", 2),
        _depth_row(day, "CIN", "c", "C", 1),
        _depth_row(day, "PIT", "de", "LDE", 1, DEFENSE, slot=1),
        _depth_row(day, "PIT", "de2", "LDE", 2, DEFENSE, slot=1),
        _depth_row(day, "PIT", "cb", "LCB", 1, DEFENSE, slot=8),
        _depth_row(day, "PIT", "nb", "NB", 1, DEFENSE, slot=12),
        _depth_row(day, "PIT", "pitqb", "QB", 1),
        # A snapshot after the cutoff, with a different WR1, must be ignored.
        _depth_row("2026-10-13T07:00:00Z", "CIN", "late", "WR", 1),
    ]
    return pl.DataFrame(rows)


def _stat(player_id, week, **values):
    base = {
        "player_id": player_id, "season_type": "REG", "week": week,
        "fantasy_points": 0.0, "fantasy_points_ppr": 0.0, "targets": 0, "target_share": 0.0, "carries": 0,
        "def_sacks": 0.0, "def_qb_hits": 0, "def_interceptions": 0, "def_pass_defended": 0,
    }
    return {**base, **values}


def _stats() -> pl.DataFrame:
    rows = [
        _stat("wr1", 1, fantasy_points_ppr=10.0, targets=6, target_share=0.20),
        _stat("wr1", 2, fantasy_points_ppr=20.0, targets=8, target_share=0.25),
        _stat("wr1", 3, fantasy_points_ppr=30.0, targets=10, target_share=0.30),
        _stat("wr1", 4, fantasy_points_ppr=40.0, targets=12, target_share=0.35),
        _stat("wr1", 6, fantasy_points_ppr=99.0, targets=99),  # the target week: never counted
        _stat("cb", 1, def_interceptions=1, def_pass_defended=2),
        _stat("cb", 2, def_pass_defended=1),
        _stat("cb", 2, season_type="POST", def_interceptions=5),
    ]
    return pl.DataFrame(rows)


def _snaps() -> pl.DataFrame:
    rows = [
        {"gsis_id": "wr1", "week": w, "offense_pct": pct, "defense_pct": 0.0}
        for w, pct in ((1, 0.8), (2, 0.9), (3, 1.0), (4, 1.0))
    ] + [
        # A game with snaps but no stat row still counts, with 0 for its stats.
        {"gsis_id": "wr2", "week": 1, "offense_pct": 0.5, "defense_pct": 0.0},
        {"gsis_id": "lt", "week": 1, "offense_pct": 1.0, "defense_pct": 0.0},
        {"gsis_id": "lt", "week": 2, "offense_pct": 0.6, "defense_pct": 0.0},
        {"gsis_id": "cb", "week": 1, "offense_pct": 0.0, "defense_pct": 1.0},
        {"gsis_id": "cb", "week": 2, "offense_pct": 0.0, "defense_pct": 0.9},
        {"gsis_id": "cb", "week": 3, "offense_pct": 0.0, "defense_pct": 0.8},
    ]
    return pl.DataFrame(rows)


def _injuries() -> pl.DataFrame:
    return pl.DataFrame([
        {"week": 6, "team": "PIT", "gsis_id": "cb", "report_status": "Out", "report_primary_injury": "Knee"},
        {"week": 6, "team": "CIN", "gsis_id": "te1", "report_status": None, "report_primary_injury": "Rest"},
        {"week": 5, "team": "CIN", "gsis_id": "wr1", "report_status": "Out", "report_primary_injury": "Ankle"},
    ])


@pytest.fixture
def loaded(monkeypatch):
    monkeypatch.setattr(team_context_module, "load_depth_charts", lambda season: _depth())
    monkeypatch.setattr(team_context_module, "load_player_stats", lambda season, summary_level: _stats())
    monkeypatch.setattr(team_context_module, "snap_pcts", lambda season: _snaps())
    monkeypatch.setattr(team_context_module, "load_injuries", lambda season: _injuries())


def _players(unit):
    return {player.slot: player for player in unit.players}


def test_offense_starters_from_the_last_depth_chart_before_the_cutoff(loaded):
    data = team_context(CTX, "PIT", CUTOFF).data

    assert data.offense.depth_as_of == "2026-10-10"
    assert [p.slot for p in data.offense.players] == ["RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "LT", "C"]
    assert _players(data.offense)["WR1"].name == "Name wr1"
    assert data.subject_slot == "QB1"  # the player is left out of the list but their slot is kept


def test_defense_is_the_base_starters_plus_the_nickel_back(loaded):
    data = team_context(CTX, "PIT", CUTOFF).data

    assert [p.slot for p in data.defense.players] == ["LDE", "LCB", "NB"]


def test_offense_usage_over_the_season_and_last_3_games(loaded):
    usage = _players(team_context(CTX, "PIT", CUTOFF).data.offense)["WR1"].usage

    assert usage.games == 4
    assert usage.points_pg == (0.0, 25.0)
    rates = {rate.label: (rate.season, rate.last3) for rate in usage.rates}
    assert rates["target share"] == pytest.approx((0.275, 0.30))
    assert rates["targets/g"] == pytest.approx((9.0, 10.0))
    assert rates["snaps"] == pytest.approx((0.925, 29 / 30))


def test_linemen_show_snaps_only(loaded):
    data = team_context(CTX, "PIT", CUTOFF).data

    assert usage_text(_players(data.offense)["LT"].usage, "PPR") == "2 games; snaps 80% (last 3: 80%)"
    assert _players(data.offense)["C"].usage.games == 0


def test_snap_only_games_count_with_zero_stats(loaded):
    usage = _players(team_context(CTX, "PIT", CUTOFF).data.offense)["WR2"].usage

    assert (usage.games, usage.points_pg) == (1, (0.0, 0.0))


def test_defense_usage_is_snaps_and_regular_season_totals(loaded):
    cb = _players(team_context(CTX, "PIT", CUTOFF).data.defense)["LCB"]

    assert cb.usage.games == 3
    assert cb.usage.points_pg is None
    assert [(r.label, round(r.season, 2), round(r.last3, 2)) for r in cb.usage.rates] == [("snaps", 0.9, 0.9)]
    assert cb.usage.totals == [("sacks", 0.0), ("QB hits", 0), ("INT", 1), ("PD", 3)]


def test_only_this_weeks_designations_are_shown(loaded):
    data = team_context(CTX, "PIT", CUTOFF).data

    assert _players(data.defense)["LCB"].injury == "Out (Knee)"
    assert _players(data.offense)["TE1"].injury is None  # listed without a designation
    assert _players(data.offense)["WR1"].injury is None  # last week's report


def test_no_depth_chart_before_the_cutoff(loaded):
    early = datetime(2026, 9, 1, tzinfo=timezone.utc)

    data = team_context(CTX, "PIT", early).data

    assert (data.offense.depth_as_of, data.offense.players, data.subject_slot) == (None, [], None)


def test_loader_failure_is_an_error_result(monkeypatch):
    def _raise(season):
        raise RuntimeError("network down")

    monkeypatch.setattr(team_context_module, "load_depth_charts", _raise)

    result = team_context(CTX, "PIT", CUTOFF)

    assert (result.status, result.error) == ("error", "RuntimeError: network down")


def test_rendered_block(loaded):
    data = team_context(CTX, "PIT", CUTOFF).data

    lines = render_team_context(data, "Joe Burrow", "Half-PPR")

    assert lines[0] == "CIN offense starters, Joe Burrow is QB1 (depth chart 2026-10-10):"
    assert (
        "  WR1 Name wr1: 12.5 Half-PPR pts/g in 4 games; target share 28% (last 3: 30%); "
        "9.0 targets/g (last 3: 10.0); snaps 92% (last 3: 97%)"
    ) in lines
    assert "PIT defense starters (depth chart 2026-10-10):" in lines
    assert "  LCB Name cb: 3 games; snaps 90% (last 3: 90%); 0 sacks, 0 QB hits, 1 INT, 3 PD — Out (Knee)" in lines


def test_rendered_block_without_a_depth_chart(loaded):
    data = team_context(CTX, "PIT", datetime(2026, 9, 1, tzinfo=timezone.utc)).data

    assert render_team_context(data, "Joe Burrow", "PPR") == [
        "CIN offense starters: no depth chart before the news cutoff",
        "PIT defense starters: no depth chart before the news cutoff",
    ]


def test_summary_leaves_out_stats_no_game_has():
    usage = summarize([{"fantasy_points": 4.0, "fantasy_points_ppr": 6.0}], "WR")

    assert usage_text(usage, "PPR") == "6.0 PPR pts/g in 1 games"
    assert usage_text(summarize([], "WR"), "PPR") == "no games this season"
