"""Exclusion log, the live table's logged filters, and the check. Run from the repo root: python -m pytest tests/"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Models"))
import nhl_predict_current as pc  # noqa: E402
from checks.exclusions import ExclusionLog, check  # noqa: E402


def skaters_page():
    return pd.DataFrame({"Rk": [1, 2, 3, 4, 5], "Player": ["Al One", "Bo Two", "Cy Three", "Gus Goalie", "Lost Goalie"],
                         "Team": ["EDM", "EDM", "BOS", "BOS", "NYR"], "Pos": ["C", "D", "LW", "G", "G"],
                         "GP": [20, 5, 20, 15, 10], "G": [10, 1, 8, 0, 0], "A": [20, 2, 9, 1, 0], "PTS": [30, 3, 17, 1, 0]})


def goalies_page():
    return pd.DataFrame({"Rk": [1], "Player": ["Gus Goalie"], "Team": ["BOS"], "Pos": ["G"], "GP": [15],
                         "G": [0], "A": [1], "PTS": [1], "W": [10], "L": [4]})


def standings():
    return pd.DataFrame({"Team": ["EDM", "NYR"], "team_gp": [20, 20], "W_team": [12, 10], "L_team": [6, 8],
                         "OL_team": [2, 2], "PTS_team": [26, 22]})                       # BOS missing: a join miss


def build(monkeypatch):
    monkeypatch.setattr(pc, "get_current_skaters", lambda s, log=None, keep_goalies=False: skaters_page())
    monkeypatch.setattr(pc, "get_current_goalies", lambda s, log=None: goalies_page())
    monkeypatch.setattr(pc, "get_current_standings", lambda s: standings())
    log, info = ExclusionLog(), {}
    players = pc.build_current_season_df(2027, log, info)
    return players, log.frame(), info


def test_live_table_logs_every_drop(monkeypatch):
    players, excl, info = build(monkeypatch)
    assert list(players["Player"]) == ["Al One"]
    by = {(r.player_name, r.reason) for r in excl.itertuples()}
    assert by == {("Gus Goalie", "goalie_on_skater_page"), ("Lost Goalie", "goalie_missing_from_goalie_page"),
                  ("Cy Three", "team_record_join_miss"), ("Gus Goalie", "team_record_join_miss"),
                  ("Bo Two", "min_team_game_share")}
    conf = dict(zip(excl["reason"], excl["configured"]))
    assert conf["goalie_on_skater_page"] and conf["min_team_game_share"]
    assert not conf["goalie_missing_from_goalie_page"] and not conf["team_record_join_miss"]
    assert info["rows"] == 4 and len(info["stats_sha256"]) == 64


def prev(keys):
    return pd.DataFrame({"player_key": keys, "rank": range(1, len(keys) + 1), "week": 8})


def pool_of(players):
    return pd.DataFrame({"rank": range(1, len(players) + 1), "player_id": players["player_key"],
                         "player_key": players["player_key"], "player_name": players["Player"],
                         "team": players["Team"], "games": players["GP"]})


def test_join_miss_of_last_weeks_player_fails(monkeypatch):
    players, excl, _ = build(monkeypatch)
    res = check(excl, pool_of(players), prev(["cy_three_bos", "al_one_edm"]))
    fails = [m["text"] for m in res.messages if m["level"] == "FAIL"]
    assert res.status == "FAIL" and len(fails) == 1 and "No. 1 Cy Three (BOS)" in fails[0]


def test_unconfigured_drops_warn_otherwise(monkeypatch):
    players, excl, _ = build(monkeypatch)
    res = check(excl, pool_of(players), prev(["al_one_edm"]))
    warns = " ".join(m["text"] for m in res.messages if m["level"] == "WARN")
    assert res.status == "WARN" and "Lost Goalie" in warns and "Cy Three" in warns


def test_traded_player_and_missing_player(monkeypatch):
    players, excl, _ = build(monkeypatch)
    res = check(excl, pool_of(players), prev(["al_one_sea", "gone_player_tor"]))
    fails = [m["text"] for m in res.messages if m["level"] == "FAIL"]
    assert len(fails) == 1 and "gone_player_tor" in fails[0] and "not_in_feed" in fails[0]


def test_configured_drop_of_last_weeks_player_is_info(monkeypatch):
    players, excl, _ = build(monkeypatch)
    res = check(excl, pool_of(players), prev(["bo_two_edm"]))
    assert any(m["level"] == "INFO" and "Bo Two" in m["text"] for m in res.messages)
