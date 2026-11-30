"""Check 2: the exclusion log.

Models/nhl_predict_current.py calls ExclusionLog.drop() at every filter (table cleaning, the goalie split, the
standings join, eligibility), so each player dropped from the candidate pool is recorded with the reason, the rule
and its threshold. Hockey-Reference tables have no player id, so `player_key` (first_last_team) is the id.
Configured reasons (MIN_TEAM_GAME_SHARE, EXCLUDE_PLAYERS, header/league-average rows, goalies' skater-page rows) never
warn; anything else (a standings join miss, a goalie missing from the goalies page) is the kind of bug that kept
Pete Crow-Armstrong off MLB's 2026 board.

check():
  FAIL  an unconfigured exclusion of a player on last week's board, or a last-week player gone from the feed
  WARN  any other unconfigured exclusion
  INFO  last-week players who left the pool by a configured rule; counts by reason
A traded player's key changes with his team, so a key miss falls back to the key's name part.
"""

from __future__ import annotations

import pandas as pd

from checks import CheckResult

COLUMNS = ["player_id", "player_key", "player_name", "team", "position", "games", "team_games",
           "reason", "rule", "threshold", "configured"]


class ExclusionLog:
    def __init__(self) -> None:
        self._parts: list[pd.DataFrame] = []

    def drop(self, df: pd.DataFrame, keep, reason: str, rule: str, threshold=None, configured: bool = True
             ) -> pd.DataFrame:
        """Return df[keep], logging every row that isn't kept."""
        keep = pd.Series(keep, index=df.index).fillna(False).astype(bool)
        dropped = df[~keep]
        if not dropped.empty:
            part = pd.DataFrame({
                "player_id": dropped.get("player_key"), "player_key": dropped.get("player_key"),
                "player_name": dropped.get("Player"), "team": dropped.get("Team"), "position": dropped.get("Pos"),
                "games": dropped.get("GP"), "team_games": dropped.get("team_gp"),
            }).reindex(columns=COLUMNS[:7]).astype(object)
            part["reason"], part["rule"] = reason, rule
            part["threshold"] = "" if threshold is None else str(threshold)
            part["configured"] = bool(configured)
            self._parts.append(part)
        return df[keep]

    def frame(self) -> pd.DataFrame:
        if not self._parts:
            return pd.DataFrame(columns=COLUMNS)
        return pd.concat(self._parts, ignore_index=True)[COLUMNS]


def reason_counts(excl: pd.DataFrame) -> dict:
    if excl.empty:
        return {}
    return {r: int(n) for r, n in excl.groupby("reason").size().sort_values(ascending=False).items()}


def _label(row) -> str:
    name = row.get("player_name")
    name = name if isinstance(name, str) and name else f"{row.get('player_key')}"
    team = row.get("team")
    return f"{name} ({team})" if isinstance(team, str) and team else name


def _base(key) -> str:
    """Name part of a player_key: 'connor_mcdavid_edm' -> 'connor_mcdavid'."""
    return str(key).rsplit("_", 1)[0] if isinstance(key, str) and "_" in key else str(key)


def _find(key: str, frame: pd.DataFrame):
    """The row for this key, or for a unique player with the same name part (a traded player)."""
    if frame.empty:
        return None
    hit = frame[frame["player_key"] == key]
    if hit.empty:
        hit = frame[frame["player_key"].map(_base) == _base(key)]
        if hit["player_name"].nunique() != 1:
            return None
    return hit.iloc[0].to_dict()


def check(excl: pd.DataFrame, pool: pd.DataFrame, prev_board: pd.DataFrame | None) -> CheckResult:
    """excl: exclusions_latest.csv; pool: pool_latest.csv (every eligible scored player, with player_key);
    prev_board: .prev_board_hart.csv (last week's 30-deep board), or None before the first one."""
    res = CheckResult("exclusions")
    excl = excl.copy()
    excl["configured"] = excl["configured"].astype(str).str.lower().isin(["true", "1"])
    counts = reason_counts(excl)
    res.details["counts"] = counts
    unconf = excl[~excl["configured"]]
    res.summary = (f"{len(excl):,} excluded ({', '.join(f'{r} {n:,}' for r, n in counts.items()) or 'none'}); "
                   f"{len(unconf)} unconfigured")
    flagged: set = set()

    if prev_board is not None and not prev_board.empty:
        for row in prev_board.sort_values("rank").to_dict("records"):
            key, rank = row["player_key"], int(row["rank"])
            if _find(key, pool) is not None:
                continue
            ex = _find(key, excl)
            if ex is None:
                res.add("FAIL", f"Last week's No. {rank} ({key}) is not in this week's feed at all (not_in_feed).")
            elif not ex["configured"]:
                flagged.add(ex["player_key"])
                res.add("FAIL", f"Last week's No. {rank} {_label(ex)} was dropped by an unconfigured reason: "
                                f"{ex['reason']} ({ex['rule']}).")
            else:
                res.add("INFO", f"Last week's No. {rank} {_label(ex)} left the pool by rule: {ex['reason']} "
                                f"({ex['rule']} {ex['threshold']}).".replace(" )", ")"))

    for row in unconf.to_dict("records"):
        if row["player_key"] in flagged:
            continue
        res.add("WARN", f"{_label(row)} excluded for an unconfigured reason: {row['reason']} ({row['rule']}).")
    res.details["unconfigured"] = unconf.astype(object).where(unconf.notna(), "").to_dict("records")
    return res
