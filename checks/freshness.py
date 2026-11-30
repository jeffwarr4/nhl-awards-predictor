"""Check 1: data freshness.

stats_through (the last date with completed games on Hockey-Reference's schedule page, the same site as the stats)
is compared with the last date whose regular-season games are all final on the NHL's own scoreboard API, which is
independent of Hockey-Reference. FAIL when:
  - stats_through trails the NHL's last completed date by more than FRESHNESS_MAX_LAG_DAYS
  - the stats are identical (sha256 of the scored inputs) to the last run's although the NHL shows games completed
    after that run's stats_through: the pages didn't update
If the scoreboard can't be reached: WARN, and a wall-clock fallback (stats older than FRESHNESS_FALLBACK_MAX_DAYS
is a WARN, not a FAIL: it could be the All-Star break). WARN when the NHL shows more games than the feed for most
matched coverage leaders.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

from checks import CheckResult

DONE_STATES = {"OFF", "FINAL"}
IGNORED_STATES = {"PPD", "SUSP", "CNCL"}   # postponed / suspended / canceled


class ScoreboardError(Exception):
    pass


def fetch_day(day: date, url_tmpl: str, cache_dir: Path, user_agent: str, timeout: float, gap_s: float) -> list:
    """[(gameState, gameType)] for every game on one local date. Finished days are cached (they don't change)."""
    cache = cache_dir / "scoreboard" / f"{day:%Y%m%d}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import requests
    try:
        r = requests.get(url_tmpl.format(iso_date=day.isoformat()), timeout=timeout,
                         headers={"User-Agent": user_agent, "Accept": "application/json"})
    except requests.RequestException as e:
        raise ScoreboardError(f"request failed ({type(e).__name__})") from e
    finally:
        time.sleep(gap_s)
    if r.status_code != 200:
        raise ScoreboardError(f"HTTP {r.status_code}")
    try:
        games = [(g["gameState"], int(g["gameType"])) for g in r.json()["games"]]
    except (ValueError, KeyError, TypeError) as e:
        raise ScoreboardError(f"format changed ({type(e).__name__})") from e
    if games and all(s in DONE_STATES | IGNORED_STATES for s, _ in games):   # a finished day never changes
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(games), encoding="utf-8")
    return games


def last_completed_date(as_of: date, fetch, lookback_days: int) -> date | None:
    """The latest local game date up to as_of whose regular-season games are all final (postponements ignored)."""
    for back in range(0, lookback_days + 1):
        day = as_of - timedelta(days=back)
        games = [s for s, t in fetch(day) if t == 2 and s not in IGNORED_STATES]
        if games and all(s in DONE_STATES for s in games):
            return day
    return None


def check(inputs: dict, as_of: date, lag_days: int, independent_date: date | None, source_error: str | None = None,
          fallback_max_days: int = 5, leader_games: list | None = None, crosscheck_games: int = 1) -> CheckResult:
    """inputs: inputs_latest.json (stats_through, stats_sha256, previous_run). independent_date: the NHL's last
    completed date (None with source_error when the scoreboard failed). leader_games: [(name, nhl, feed)]."""
    res = CheckResult("freshness")
    through = date.fromisoformat(inputs["stats_through"])
    res.details.update({"as_of": as_of.isoformat(), "lag_days": lag_days, "stats_through": through.isoformat(),
                        "independent_last_game": independent_date.isoformat() if independent_date else None})
    if independent_date is None:
        res.summary = f"Stats through {through}; NHL scoreboard unavailable (as of {as_of})"
        res.add("WARN", f"The NHL scoreboard unavailable ({source_error or 'no completed games found'}); "
                        f"freshness checked by the calendar only.")
        if (as_of - through).days > fallback_max_days:
            res.add("WARN", f"Stats through {through} are {(as_of - through).days} days old (fallback limit "
                            f"{fallback_max_days}); fine over the All-Star break, otherwise the feed is stale.")
    else:
        gap = (independent_date - through).days
        res.summary = f"Stats through {through}; the NHL's last completed games {independent_date} (lag {lag_days} d)"
        if gap > lag_days:
            res.add("FAIL", f"Stale stats: Hockey-Reference is through {through}, but the NHL shows games "
                            f"completed through {independent_date} ({gap} days later; limit {lag_days}).")
        else:
            res.add("PASS", f"Stats through {through}; the NHL's last completed games {independent_date}.")

    prev = inputs.get("previous_run")
    if prev and prev.get("stats_sha256") == inputs.get("stats_sha256"):
        prev_through = date.fromisoformat(prev.get("stats_through") or inputs["stats_through"])
        if independent_date is not None and independent_date > prev_through:
            res.add("FAIL", f"Stats unchanged since the last run ({prev.get('updated_utc')}, through {prev_through}), "
                            f"though the NHL shows games completed through {independent_date}.")
        else:
            res.add("INFO", f"Same stats as the last run ({prev.get('updated_utc')}): a rerun with no new games.")

    if leader_games:
        ahead = [(n, s, f) for n, s, f in leader_games if s - f >= crosscheck_games]
        if len(ahead) > len(leader_games) / 2:
            eg = "; ".join(f"{n} {s} vs {f}" for n, s, f in ahead[:3])
            res.add("WARN", f"the NHL shows more games than the feed for {len(ahead)} of {len(leader_games)} leaders "
                            f"({eg}). Normal if games finished after Hockey-Reference updated.")
    return res
