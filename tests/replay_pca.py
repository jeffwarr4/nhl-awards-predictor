"""Simulate the 2026 MLB failure (Pete Crow-Armstrong off every board) on the live NHL board. Run by hand, from the
repo root (it fetches Hockey-Reference once and the NHL API, so it isn't part of pytest):

    python -m tests.replay_pca --outdir <scratch>

Hockey-Reference only serves season-to-date pages, so there's no week replay; "last week" is simulated by moving
the schedule's stats_through back a week. Production code has no test hooks; this monkeypatches.
  (a1) stale site: last week's run, then this week's run where the schedule *and* stats are still last week's.
       Must FAIL against the NHL's scoreboard.
  (a2) stale stats page: last week's run, then this week's run where the schedule moved on but the stats are
       identical (last week's stats fed in as this week's). Must FAIL on the unchanged stats.
  (b)  join miss: the model's No. 1 loses his standings row (as a team-code mismatch would do). Seeded with the
       repo's board and last week's snapshot, so he was on last week's board. Must FAIL and name him.
Exit code 0 only if all three FAILed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Models"))

import config  # noqa: E402
import nhl_predict_current as pc  # noqa: E402
from checks import run_checks  # noqa: E402

TEAM_COLS = ["team_gp", "W_team", "L_team", "OL_team", "PTS_team", "team_win_pct", "team_pts_pct"]


def fails(report: dict) -> list:
    return [m["text"] for c in report["checks"] for m in c["messages"] if m["level"] == "FAIL"]


def show(title: str, report: dict) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}\n{run_checks.to_markdown(report)}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    season = config.SEASON_END_YEAR

    # Each Hockey-Reference page is fetched once and reused by every run below
    pages: dict = {}
    real_fetch = pc.fetch_html
    pc.fetch_html = lambda url, *x, **kw: pages[url] if url in pages else pages.setdefault(url, real_fetch(url))
    first, through = pc.get_season_calendar(season)
    last_week = through - timedelta(days=7)
    real_calendar, real_context = pc.get_season_calendar, pc.add_team_context
    ok = True

    def run_as_of(outdir: Path, stats_through) -> None:
        pc.get_season_calendar = lambda s: (first, stats_through)
        pc.run(outdir, publish=False)

    try:
        # (a1) the whole site is a week stale
        d = a.outdir / "a1_stale_site"
        shutil.rmtree(d, ignore_errors=True)
        run_as_of(d, last_week)                          # last week's real run
        run_as_of(d, last_week)                          # this week: schedule and stats unchanged
        report = run_checks.run(d)
        show(f"(a1) STALE SITE: this week's run still says stats through {last_week}", report)
        ok &= report["status"] == "FAIL" and any(last_week.isoformat() in t for t in fails(report))

        # (a2) the schedule moved on, the stats page didn't: last week's stats fed in as this week's
        d = a.outdir / "a2_stale_stats"
        shutil.rmtree(d, ignore_errors=True)
        run_as_of(d, last_week)
        run_as_of(d, through)
        report = run_checks.run(d)
        show(f"(a2) STALE STATS: this week's run (through {through}) got last week's stats", report)
        ok &= report["status"] == "FAIL" and any("unchanged" in t for t in fails(report))

        # (b) join miss on the current No. 1
        d = a.outdir / "b_join_miss"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        live = config.PREDICTIONS / str(season)
        for f in ("board_hart_latest.csv", ".prev_board_hart.csv"):
            shutil.copy(live / f, d / f)
        pc.get_season_calendar = lambda s: (first, through)
        top = pc.predict_current_hart_v2(season).iloc[0]
        print(f"\nForcing a standings join miss for the model's No. 1: {top['Player']} ({top['Team']})")

        def broken(players, standings):
            out = real_context(players, standings)
            out.loc[(out["Player"] == top["Player"]) & (out["Team"] == top["Team"]), TEAM_COLS] = None
            return out

        pc.add_team_context = broken
        pc.run(d, publish=False)
        report = run_checks.run(d)
        show(f"(b) JOIN MISS: {top['Player']} dropped by a failed standings join", report)
        ok &= report["status"] == "FAIL" and any(top["Player"] in t for t in fails(report))
    finally:
        pc.get_season_calendar, pc.add_team_context, pc.fetch_html = real_calendar, real_context, real_fetch

    print(f"\nPCA simulation: {'all three FAILED as they should' if ok else 'NOT CAUGHT'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
