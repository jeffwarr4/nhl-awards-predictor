"""Check 3: independent coverage.

The top COVERAGE_TOP_N players in each COVERAGE_STATS leaderboard come from the NHL's own stats API, which is
independent of Hockey-Reference, so a stale or broken model feed can't fool the check: points and goals among
skaters, and save % among goalies with at least COVERAGE_GOALIE_MIN_GP_SHARE of the most games any goalie has played.
Each leader is matched to the model's feed by name + team (NHL codes mapped by COVERAGE_TEAM_CODES), then normalized
name (any team, for trades), then COVERAGE_ALIASES, then last name + team (uncertain: WARN at best):
  OK     in the pool at rank <= the stat's COVERAGE_WARN_RANK (None = any rank)
  WARN   in the pool but ranked lower (the model's judgment; listed for review, never blocks)
  RULE   excluded by a configured rule (under the games share): shown, never blocks
  FAIL   excluded for an unconfigured reason (a standings join miss, a goalie missing from the goalies page), or
         not in the feed at all
If the source can't be reached or its format changed: WARN and carry on.
Requests: skater summaries sorted by points and by goals, and one goalie summary (3), CHECKS_REQUEST_GAP_S apart,
cached per fetch date in CHECKS_CACHE.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from checks import CheckResult

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


class SourceError(Exception):
    """The independent source is unreachable or its format changed."""


# ------------------------
# Names
# ------------------------
def norm_name(name) -> str:
    if not isinstance(name, str):
        return ""
    n = unicodedata.normalize("NFKD", name)
    n = "".join(ch for ch in n if not unicodedata.combining(ch)).lower()
    n = n.replace("'", "").replace("’", "").replace(".", "").replace("-", " ")
    return " ".join(p for p in re.sub(r"[^a-z0-9 ]+", " ", n).split() if p not in SUFFIXES)


def last_name(name) -> str:
    parts = norm_name(name).split()
    return parts[-1] if parts else ""


# ------------------------
# Source
# ------------------------
def fetch_json(url: str, cache_file: Path, user_agent: str, timeout: float, gap_s: float) -> dict:
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    import requests
    try:
        r = requests.get(url, headers={"User-Agent": user_agent, "Accept": "application/json"}, timeout=timeout)
    except requests.RequestException as e:
        raise SourceError(f"request failed ({type(e).__name__})") from e
    finally:
        time.sleep(gap_s)
    if r.status_code != 200:
        raise SourceError(f"HTTP {r.status_code}")
    try:
        data = r.json()
    except ValueError as e:
        raise SourceError("response is not JSON") from e
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    return data


def parse_rows(data: dict, kind: str) -> pd.DataFrame:
    """NHL stats REST JSON -> one row per player: name, team (his current one), games and every stat field."""
    try:
        rows = []
        for r in data["data"]:
            name = r["skaterFullName"] if kind == "skater" else r["goalieFullName"]
            rows.append({**r, "source_id": str(r["playerId"]), "name": name,
                         "team": str(r.get("teamAbbrevs") or "").split(",")[-1].strip(),
                         "games": float(r["gamesPlayed"])})
    except (KeyError, TypeError) as e:
        raise SourceError(f"format changed (missing {e})") from e
    return pd.DataFrame(rows)


def fetch_leaders(season_end_year: int, stats: dict, skater_url: str, goalie_url: str, limit: int, top_n: int,
                  goalie_min_gp_share: float, cache_dir: Path, user_agent: str, timeout: float, gap_s: float
                  ) -> tuple[dict, list]:
    """{stat: DataFrame of its top_n (name, team, games, value)}, [errors]."""
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    season_id = f"{season_end_year - 1}{season_end_year}"
    frames: dict = {}
    errors: list = []
    for stat, (label, kind, field) in stats.items():
        try:
            if kind == "skater":
                url = skater_url.format(limit=limit, sort=field, season_id=season_id)
                df = parse_rows(fetch_json(url, cache_dir / day / f"{season_id}_skaters_{field}.json",
                                           user_agent, timeout, gap_s), kind)
            else:
                url = goalie_url.format(season_id=season_id)
                df = parse_rows(fetch_json(url, cache_dir / day / f"{season_id}_goalies.json",
                                           user_agent, timeout, gap_s), kind)
                if len(df):
                    df = df[df["games"] >= goalie_min_gp_share * df["games"].max()]
            if field not in df.columns and len(df):
                raise SourceError(f"format changed (no {field})")
            df = df.assign(value=pd.to_numeric(df[field], errors="coerce").round(3) if len(df) else [])
            frames[stat] = df.sort_values("value", ascending=False).head(top_n).reset_index(drop=True)
        except SourceError as e:
            errors.append(f"{label}: {e}")
    return frames, errors


# ------------------------
# Matching
# ------------------------
def _feed_table(pool: pd.DataFrame, excl: pd.DataFrame) -> pd.DataFrame:
    """Everyone the model saw: pool rows (rank) + exclusion rows (reason), with normalized names."""
    p = pool.assign(where="pool")[["player_id", "player_name", "team", "games", "rank", "where"]]
    # A goalie's skater-page row is a by-design duplicate of his goalies-page row: match the real one
    excl = excl[excl["reason"] != "goalie_on_skater_page"]
    e = excl.assign(where="excluded", rank=pd.NA)[["player_id", "player_name", "team", "games", "rank", "where",
                                                    "reason", "rule", "configured"]]
    feed = pd.concat([p, e], ignore_index=True)
    feed["configured"] = feed["configured"].astype(str).str.lower().isin(["true", "1"])
    feed["norm"] = feed["player_name"].map(norm_name)
    feed["last"] = feed["player_name"].map(last_name)
    return feed[feed["norm"] != ""]


def match(leader: dict, feed: pd.DataFrame, team_map: dict, aliases: dict) -> tuple[pd.Series | None, str]:
    """(matched feed row, how). Pool rows win over exclusion rows when a name appears in both."""
    team = team_map.get(leader["team"], leader["team"])
    name = norm_name(aliases.get(leader["name"], leader["name"]))

    def pick(rows: pd.DataFrame):
        if rows.empty:
            return None
        return rows.sort_values("where", key=lambda s: s.map({"pool": 0, "excluded": 1})).iloc[0]

    hit = pick(feed[(feed["norm"] == name) & (feed["team"] == team)])
    if hit is not None:
        return hit, "name+team"
    same = feed[feed["norm"] == name]
    if same["player_id"].nunique() == 1:
        return pick(same), "name"
    hit = pick(feed[(feed["last"] == last_name(leader["name"])) & (feed["team"] == team)])
    if hit is not None:
        return hit, "last name+team (uncertain)"
    return None, "none"


def classify(hit: pd.Series | None, how: str, warn_rank: int | None) -> tuple[str, str]:
    """warn_rank None: presence only (in the pool is OK at any rank)."""
    if hit is None:
        return "FAIL", "not in the model's feed at all (no name, name+team or last-name+team match)"
    if hit["where"] == "pool":
        rank = int(hit["rank"])
        if warn_rank is None or rank <= warn_rank:
            status, note = "OK", f"rank {rank}"
        else:
            status, note = "WARN", f"rank {rank} (below {warn_rank})"
    elif hit["configured"]:
        status, note = "RULE", f"excluded by rule: {hit['reason']}"
    else:
        status, note = "FAIL", f"excluded for an unconfigured reason: {hit['reason']} ({hit['rule']})"
    if how.startswith("last name") and status in ("OK", "RULE"):
        status, note = "WARN", f"{note}; matched to {hit['player_name']} by last name + team only"
    return status, note


def check(leaders: dict, errors: list, pool: pd.DataFrame, excl: pd.DataFrame, stats: dict, team_map: dict,
          aliases: dict, warn_rank) -> CheckResult:
    """warn_rank: one rank for every stat, or {stat: rank or None} (None = presence only)."""
    res = CheckResult("coverage")
    rank_for = (lambda s: warn_rank.get(s)) if isinstance(warn_rank, dict) else (lambda s: warn_rank)
    for err in errors:
        res.add("WARN", f"Independent source unavailable for {err}. Coverage not checked for that stat.")
    feed = _feed_table(pool, excl)
    rows, leader_games = [], []
    for stat, df in leaders.items():
        label = stats[stat][0]
        for i, ld in enumerate(df.to_dict("records"), start=1):
            hit, how = match(ld, feed, team_map, aliases)
            status, note = classify(hit, how, rank_for(stat))
            rows.append({"stat": label, "pos": i, "leader": ld["name"], "team": ld["team"], "value": int(ld["value"]) if float(ld["value"]).is_integer() else ld["value"],
                         "status": status, "note": note, "match": how,
                         "model_name": None if hit is None else hit["player_name"]})
            if status in ("WARN", "FAIL"):
                res.add(status, f"{label} No. {i} {ld['name']} ({ld['team']}, {ld['value']}): {note}.")
            if hit is not None and pd.notna(hit["games"]):
                leader_games.append((ld["name"], int(ld["games"]), int(hit["games"])))
    counts = pd.Series([r["status"] for r in rows]).value_counts().to_dict() if rows else {}
    res.details.update({"leaders": rows, "leader_games": leader_games, "counts": counts})
    res.summary = (f"{len(rows)} leaders: " + ", ".join(f"{counts[k]} {k}" for k in ("OK", "RULE", "WARN", "FAIL")
                                                         if k in counts)) if rows else "No leaders checked"
    if not rows and not errors:
        res.add("WARN", "The independent source returned no leaders.")
    return res
