import polars as pl

import ffassistant.ingest.gazetteer as gazetteer_module
from ffassistant.ingest.gazetteer import load_gazetteer, name_key


def _rosters() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"gsis_id": "00-1", "full_name": "Josh Allen", "position": "QB", "team": "BUF", "week": 10},
            {"gsis_id": "00-2", "full_name": "Josh Allen", "position": "LB", "team": "JAX", "week": 10},
            {"gsis_id": "00-3", "full_name": "Sauce Gardner", "position": "CB", "team": "NYJ", "week": 9},
            {"gsis_id": "00-3", "full_name": "Sauce Gardner", "position": "CB", "team": "IND", "week": 10},
            {"gsis_id": "00-4", "full_name": "Joe Thuney", "position": "OL", "team": "CHI", "week": 10},
            {"gsis_id": "00-5", "full_name": "Marvin Harrison Jr.", "position": "WR", "team": "ARI", "week": 10},
            {"gsis_id": None, "full_name": "No Id", "position": "WR", "team": "ARI", "week": 10},
            {"gsis_id": "00-6", "full_name": "Filler", "position": "WR", "team": "WAS", "week": 10},
            {"gsis_id": "00-7", "full_name": "Filler", "position": "WR", "team": "NYG", "week": 10},
            {"gsis_id": "00-8", "full_name": "Filler", "position": "WR", "team": "LA", "week": 10},
            {"gsis_id": "00-9", "full_name": "Filler", "position": "WR", "team": "LAC", "week": 10},
        ]
    )


def _teams() -> pl.DataFrame:
    rows = [
        ("ARI", "Arizona Cardinals", "Cardinals"),
        ("BUF", "Buffalo Bills", "Bills"),
        ("CHI", "Chicago Bears", "Bears"),
        ("IND", "Indianapolis Colts", "Colts"),
        ("JAX", "Jacksonville Jaguars", "Jaguars"),
        ("LA", "Los Angeles Rams", "Rams"),
        ("LAC", "Los Angeles Chargers", "Chargers"),
        ("LAR", "Los Angeles Rams", "Rams"),
        ("NYG", "New York Giants", "Giants"),
        ("NYJ", "New York Jets", "Jets"),
        ("STL", "St. Louis Rams", "Rams"),
        ("WAS", "Washington Commanders", "Commanders"),
    ]
    return pl.DataFrame(
        [{"team_abbr": a, "team_name": n, "team_nick": k} for a, n, k in rows]
    )


def _gazetteer(monkeypatch):
    monkeypatch.setattr(gazetteer_module, "load_rosters", lambda season: _rosters())
    monkeypatch.setattr(gazetteer_module, "load_teams", _teams)
    return load_gazetteer(2026)


def test_every_position_is_included(monkeypatch):
    players = _gazetteer(monkeypatch).players

    assert players["joe thuney"] == [("00-4", "CHI")]


def test_latest_roster_row_per_player(monkeypatch):
    assert _gazetteer(monkeypatch).players["sauce gardner"] == [("00-3", "IND")]


def test_name_clash_maps_to_every_player(monkeypatch):
    assert _gazetteer(monkeypatch).players["josh allen"] == [("00-1", "BUF"), ("00-2", "JAX")]


def test_player_keys_drop_suffix(monkeypatch):
    assert _gazetteer(monkeypatch).players["marvin harrison"] == [("00-5", "ARI")]


def test_team_name_and_nickname_are_aliases(monkeypatch):
    teams = _gazetteer(monkeypatch).teams

    assert teams["Washington Commanders"] == "WAS"
    assert teams["Commanders"] == "WAS"


def test_city_alias_only_when_unique(monkeypatch):
    teams = _gazetteer(monkeypatch).teams

    assert teams["Washington"] == "WAS"
    assert "New York" not in teams
    assert "Los Angeles" not in teams


def test_abbreviations_are_not_aliases(monkeypatch):
    teams = _gazetteer(monkeypatch).teams

    assert "WAS" not in teams and "BUF" not in teams


def test_only_current_teams(monkeypatch):
    teams = _gazetteer(monkeypatch).teams

    assert teams["Rams"] == "LA"
    assert "St Louis Rams" not in teams
    assert "LAR" not in teams.values()


def test_name_key():
    assert name_key("A.J. Brown") == name_key("AJ Brown") == "aj brown"
    assert name_key("Marvin Harrison Jr.") == "marvin harrison"
    assert name_key("Ja’Marr  Chase") == "ja'marr chase"


def test_find_matches_team_aliases_case_sensitively(monkeypatch):
    gazetteer = _gazetteer(monkeypatch)

    assert gazetteer.find("The Bills beat the Jets").teams == {"BUF", "NYJ"}
    assert gazetteer.find("He paid his bills and the jets flew over").teams == set()


def test_find_matches_player_names_in_any_case(monkeypatch):
    mentions = _gazetteer(monkeypatch).find("JOE THUNEY and sauce gardner")

    assert mentions.players == [[("00-4", "CHI")], [("00-3", "IND")]]


def test_positions_come_from_each_players_latest_roster_row(monkeypatch):
    positions = _gazetteer(monkeypatch).positions

    assert (positions["00-1"], positions["00-2"], positions["00-3"]) == ("QB", "LB", "CB")
    assert None not in positions
