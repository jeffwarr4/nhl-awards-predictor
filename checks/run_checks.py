"""Run the three board checks on a scored board and write predictions/{season}/checks/checks_latest.{json,md}.

Reads what `Models/nhl_predict_current.py --no-publish` wrote: board_hart_latest.csv, .prev_board_hart.csv, and in checks/
inputs_latest.json, pool_latest.csv and exclusions_latest.csv. Appends the summary to $GITHUB_STEP_SUMMARY when
set. Exits 1 on any FAIL, so the workflow's publish steps don't run.

Run:
    python -m checks.run_checks                          # live board
    python -m checks.run_checks --outdir <dir> --as-of 2026-12-05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

import config
from checks import CheckResult, worst
from checks import coverage, exclusions, freshness

ICON = {"PASS": "✅", "OK": "✅", "WARN": "⚠️", "FAIL": "❌", "RULE": "➖", "INFO": "ℹ️"}


def checks_dir(outdir: Path) -> Path:
    return Path(outdir) / config.CHECKS_DIRNAME


def independent_last_game(as_of: date) -> tuple[date | None, str | None]:
    """The NHL scoreboard's last completed regular-season date up to as_of, or (None, error)."""
    fetch = lambda d: freshness.fetch_day(d, config.FRESHNESS_SCOREBOARD_URL, config.CHECKS_CACHE,
                                          config.CHECKS_USER_AGENT, config.CHECKS_TIMEOUT_S, config.CHECKS_REQUEST_GAP_S)
    try:
        return freshness.last_completed_date(as_of, fetch, config.FRESHNESS_LOOKBACK_DAYS), None
    except freshness.ScoreboardError as e:
        return None, str(e)


def run(outdir: Path, as_of: date | None = None, independent: tuple | None = None,
        leaders: tuple | None = None) -> dict:
    """Run all checks; write checks_latest.json/.md; return the report. `independent` ((date, error), as from
    independent_last_game) and `leaders` ((frames, errors), as from coverage.fetch_leaders) can be passed by tests."""
    cdir = checks_dir(outdir)
    inputs = json.loads((cdir / "inputs_latest.json").read_text(encoding="utf-8"))
    season = int(inputs["season"])
    pool = pd.read_csv(cdir / "pool_latest.csv", dtype={"player_id": str})
    excl = pd.read_csv(cdir / "exclusions_latest.csv", dtype={"player_id": str})
    prev_path = Path(outdir) / ".prev_board_hart.csv"
    prev = pd.read_csv(prev_path) if prev_path.exists() else None
    if prev is not None and len(prev) and int(prev["week"].iloc[0]) >= int(inputs["week"]):
        prev = None   # not an earlier week's board
    board = pd.read_csv(Path(outdir) / "board_hart_latest.csv", nrows=1)
    as_of = as_of or datetime.now(timezone.utc).date()

    if leaders is None:
        leaders = coverage.fetch_leaders(
            season, config.COVERAGE_STATS, config.COVERAGE_SKATER_URL, config.COVERAGE_GOALIE_URL,
            config.COVERAGE_FETCH_LIMIT, config.COVERAGE_TOP_N, config.COVERAGE_GOALIE_MIN_GP_SHARE,
            config.CHECKS_CACHE, config.CHECKS_USER_AGENT, config.CHECKS_TIMEOUT_S, config.CHECKS_REQUEST_GAP_S)
    cov = coverage.check(leaders[0], leaders[1], pool, excl, config.COVERAGE_STATS, config.COVERAGE_TEAM_CODES,
                         config.COVERAGE_ALIASES, config.COVERAGE_WARN_RANK)
    ind_date, ind_err = independent if independent is not None else independent_last_game(as_of)
    fresh = freshness.check(inputs, as_of, config.FRESHNESS_MAX_LAG_DAYS, ind_date, ind_err,
                            config.FRESHNESS_FALLBACK_MAX_DAYS, cov.details.get("leader_games"),
                            config.FRESHNESS_CROSSCHECK_GAMES)
    exc = exclusions.check(excl, pool, prev)

    results = [fresh, exc, cov]
    report = _report(results, season, inputs, as_of, board)
    _write(cdir, report)
    return report


def _report(results: list, season: int, inputs: dict, as_of: date, board: pd.DataFrame | None) -> dict:
    return {
        "status": worst(*(r.status for r in results)),
        "sport": "NHL", "season": season, "week": inputs.get("week"), "stats_through": inputs.get("stats_through"),
        "as_of": as_of.isoformat(), "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "board": None if board is None else {"week": int(board["week"].iloc[0]),
                                             "updated_utc": str(board["updated_utc"].iloc[0])},
        "thresholds": {"FRESHNESS_MAX_LAG_DAYS": config.FRESHNESS_MAX_LAG_DAYS, "COVERAGE_TOP_N": config.COVERAGE_TOP_N,
                       "COVERAGE_WARN_RANK": config.COVERAGE_WARN_RANK},
        "checks": [r.to_dict() for r in results],
    }


def _write(cdir: Path, report: dict) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "checks_latest.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (cdir / "checks_latest.md").write_text(to_markdown(report), encoding="utf-8")


def to_markdown(report: dict) -> str:
    st = report["status"]
    wk = f"Week {report['week']}, " if report.get("week") else ""
    lines = [f"## {ICON[st]} NHL board checks: {st}",
             f"{report['season'] - 1}-{str(report['season'])[-2:]} {wk}stats through {report['stats_through']}, "
             f"checked {report['checked_utc']} UTC (as of {report['as_of']})", "",
             "| Check | Status | Summary |", "|---|---|---|"]
    for c in report["checks"]:
        lines.append(f"| {c['name'].capitalize()} | {ICON[c['status']]} {c['status']} | {c['summary']} |")
    issues = [(c["name"], m) for c in report["checks"] for m in c["messages"] if m["level"] in ("FAIL", "WARN")]
    if issues:
        lines += ["", "### Needs review"]
        lines += [f"- {ICON[m['level']]} **{m['level']}** ({name}): {m['text']}" for name, m in issues]
    info = [m["text"] for c in report["checks"] for m in c["messages"] if m["level"] == "INFO"]
    if info:
        lines += ["", "### Notes"] + [f"- {t}" for t in info]
    cov = next((c for c in report["checks"] if c["name"] == "coverage"), None)
    if cov and cov["details"].get("leaders"):
        lines += ["", "### Coverage (independent source: NHL stats API)", "", "| Stat | # | Leader | Value | Model | Status |",
                  "|---|---|---|---|---|---|"]
        for r in cov["details"]["leaders"]:
            lines.append(f"| {r['stat']} | {r['pos']} | {r['leader']} ({r['team']}) | {r['value']} | {r['note']} | "
                         f"{ICON[r['status']]} {r['status']} |")
    return "\n".join(lines) + "\n"


def emit(report: dict, md: str) -> None:
    """Print, add to the Actions job summary, and exit 1 on FAIL."""
    print(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    if report["status"] == "FAIL":
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write("checks_failed=true\n")
        for c in report["checks"]:
            for m in c["messages"]:
                if m["level"] == "FAIL":
                    print(f"::error title=Board check failed ({c['name']})::{m['text']}")
        raise SystemExit("Board checks FAILED: nothing was published. See the checks summary above.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, default=config.SEASON_END_YEAR)
    p.add_argument("--outdir", type=Path, default=None, help="board folder (default predictions/{season})")
    p.add_argument("--as-of", type=date.fromisoformat, default=None, help="check as if run on this date")
    a = p.parse_args()
    outdir = a.outdir or config.PREDICTIONS / str(a.season)
    report = run(outdir, a.as_of)
    emit(report, (checks_dir(outdir) / "checks_latest.md").read_text(encoding="utf-8"))


def gate(outdir: Path) -> CheckResult:
    """For --publish-only: PASS/WARN checks for exactly this board, else FAIL with the reason."""
    res = CheckResult("gate")
    path = checks_dir(outdir) / "checks_latest.json"
    if not path.exists():
        res.add("FAIL", f"No {path}: run python -m checks.run_checks first (or --skip-checks locally).")
        return res
    rep = json.loads(path.read_text(encoding="utf-8"))
    board = pd.read_csv(Path(outdir) / "board_hart_latest.csv", nrows=1)
    cur = {"week": int(board["week"].iloc[0]), "updated_utc": str(board["updated_utc"].iloc[0])}
    if rep.get("board") != cur:
        res.add("FAIL", f"checks_latest.json is for board {rep.get('board')}, not this board {cur}: rerun the checks.")
    elif rep["status"] == "FAIL":
        res.add("FAIL", "The board checks FAILED for this board; not publishing.")
    return res


if __name__ == "__main__":
    main()
