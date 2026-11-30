"""Coverage check: NHL API parsing, goalie filter, matching, statuses, outage. Run: python -m pytest tests/"""

import pandas as pd
import pytest

from checks import coverage
from checks.coverage import SourceError, check, parse_rows

STATS = {"points": ("Points", "skater", "points"), "goals": ("Goals", "skater", "goals"),
         "save_pct": ("Save %", "goalie", "savePct")}
TEAM_MAP = {"VGK": "VEG"}


def pool():
    return pd.DataFrame({"rank": [1, 2, 20, 3], "player_id": ["mc", "ei", "sl", "ul"],
                         "player_name": ["Connor McDavid", "Jack Eichel", "Juraj Slafkovský", "Linus Ullmark"],
                         "team": ["EDM", "VEG", "MTL", "OTT"], "games": [28, 26, 27, 15]})


def excl():
    return pd.DataFrame({
        "player_id": ["ul", "sh", "aa"], "player_key": ["linus_ullmark_ott", "igor_shesterkin_nyr", "al_a_bos"],
        "player_name": ["Linus Ullmark", "Igor Shesterkin", "Al A"], "team": ["OTT", "NYR", "BOS"],
        "position": ["G", "G", "C"], "games": [15, 20, 20], "team_games": [27, None, 27],
        "reason": ["goalie_on_skater_page", "team_record_join_miss", "min_team_game_share"],
        "rule": ["goalies page", "standings join", "MIN_TEAM_GAME_SHARE"], "threshold": ["", "", "0.6"],
        "configured": [True, False, True]})


def leaders(stat, *rows):
    return {stat: pd.DataFrame([{"name": n, "team": t, "value": v, "games": g, "source_id": n} for n, t, v, g in rows])}


def statuses(res):
    return [(r["leader"], r["status"]) for r in res.details["leaders"]]


def run(stat, *rows, warn=None):
    warn = warn or {"points": 15, "goals": None, "save_pct": None}
    return check(leaders(stat, *rows), [], pool(), excl(), STATS, TEAM_MAP, {}, warn)


def test_team_codes_accents_and_ranks():
    res = run("points", ("Connor McDavid", "EDM", 62, 29), ("Jack Eichel", "VGK", 40, 27),
              ("Juraj Slafkovsky", "MTL", 35, 27))
    assert statuses(res) == [("Connor McDavid", "OK"), ("Jack Eichel", "OK"), ("Juraj Slafkovsky", "WARN")]


def test_presence_only_stats():
    assert statuses(run("goals", ("Juraj Slafkovsky", "MTL", 20, 27))) == [("Juraj Slafkovsky", "OK")]


def test_goalie_matches_his_real_row_not_the_skater_page_duplicate():
    res = run("save_pct", ("Linus Ullmark", "OTT", 0.933, 15))
    assert statuses(res) == [("Linus Ullmark", "OK")]


def test_goalie_join_miss_fails():
    res = run("save_pct", ("Igor Shesterkin", "NYR", 0.925, 20))
    assert res.status == "FAIL" and "team_record_join_miss" in res.details["leaders"][0]["note"]


def test_rule_and_absent():
    res = run("goals", ("Al A", "BOS", 20, 20), ("Nobody Here", "SEA", 19, 20))
    assert statuses(res) == [("Al A", "RULE"), ("Nobody Here", "FAIL")]


def test_parse_rows_and_traded_team():
    df = parse_rows({"data": [{"playerId": 1, "skaterFullName": "A B", "teamAbbrevs": "SEA,EDM",
                               "gamesPlayed": 20, "points": 30}]}, "skater")
    assert df.iloc[0]["team"] == "EDM" and df.iloc[0]["games"] == 20
    with pytest.raises(SourceError):
        parse_rows({"rows": []}, "skater")


def test_fetch_leaders_goalie_filter_and_outage(tmp_path, monkeypatch):
    goalies = {"data": [{"playerId": i, "goalieFullName": n, "teamAbbrevs": "BOS", "gamesPlayed": gp, "savePct": sv}
                        for i, (n, gp, sv) in enumerate([("Starter", 20, 0.915), ("Backup", 5, 0.950),
                                                         ("Other", 13, 0.920)])]}
    skaters = {"data": [{"playerId": 9, "skaterFullName": "S K", "teamAbbrevs": "EDM", "gamesPlayed": 20,
                         "points": 30, "goals": 12}]}
    monkeypatch.setattr(coverage, "fetch_json", lambda url, *a: goalies if "goalie" in url else skaters)
    frames, errors = coverage.fetch_leaders(2027, STATS, "skater{limit}{sort}{season_id}", "goalie{season_id}",
                                            50, 5, 0.6, tmp_path, "ua", 1, 0)
    assert errors == [] and list(frames["save_pct"]["name"]) == ["Other", "Starter"]   # Backup: 5 < 0.6 x 20

    def boom(*a):
        raise SourceError("HTTP 503")
    monkeypatch.setattr(coverage, "fetch_json", boom)
    frames, errors = coverage.fetch_leaders(2027, STATS, "s{limit}{sort}{season_id}", "g{season_id}",
                                            50, 5, 0.6, tmp_path, "ua", 1, 0)
    assert frames == {} and len(errors) == 3
    assert check(frames, errors, pool(), excl(), STATS, TEAM_MAP, {}, 15).status == "WARN"
