"""Freshness check. Run from the repo root: python -m pytest tests/"""

from datetime import date

from checks.freshness import check, last_completed_date


def board_days(days: dict):
    """fetch() stub: {date: [gameState, ...]} of regular-season games (gameType 2)."""
    return lambda d: [(s, 2) for s in days.get(d, [])]


def inputs(through="2026-11-27", sha="abc", previous=None):
    return {"stats_through": through, "stats_sha256": sha, "previous_run": previous}


def levels(res, level):
    return [m["text"] for m in res.messages if m["level"] == level]


def test_last_completed_date_nhl_states():
    days = {date(2026, 11, 29): ["FUT", "PRE"], date(2026, 11, 28): ["OFF", "LIVE"],
            date(2026, 11, 27): ["OFF", "FINAL", "PPD"]}
    assert last_completed_date(date(2026, 11, 29), board_days(days), 14) == date(2026, 11, 27)


def test_preseason_and_break():
    assert last_completed_date(date(2026, 10, 5), lambda d: [("OFF", 1)], 3) is None
    assert last_completed_date(date(2027, 2, 20), board_days({date(2027, 2, 10): ["OFF"]}), 14) == date(2027, 2, 10)


def test_lag_and_stale():
    assert check(inputs("2026-11-26"), date(2026, 11, 28), 1, date(2026, 11, 27)).status == "PASS"
    res = check(inputs("2026-11-20"), date(2026, 11, 29), 1, date(2026, 11, 28))
    assert res.status == "FAIL" and "Hockey-Reference is through 2026-11-20" in levels(res, "FAIL")[0]


def test_unchanged_stats():
    prev = {"stats_through": "2026-11-20", "stats_sha256": "abc", "updated_utc": "2026-11-21 15:19"}
    res = check(inputs(previous=prev), date(2026, 11, 29), 1, date(2026, 11, 28))
    assert res.status == "FAIL" and "unchanged" in levels(res, "FAIL")[0]
    prev = {**prev, "stats_through": "2026-11-28"}
    assert check(inputs("2026-11-28", previous=prev), date(2026, 11, 29), 1, date(2026, 11, 28)).status == "PASS"


def test_scoreboard_down_warns():
    res = check(inputs("2026-11-15"), date(2026, 11, 28), 1, None, "HTTP 503", fallback_max_days=5)
    assert res.status == "WARN" and len(levels(res, "WARN")) == 2
