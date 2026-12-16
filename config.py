# config.py
# ---------------------------------------------------------------
# Single source of truth for nhl-awards-predictor: seasons, paths,
# feature list and in-season scoring knobs.
#
# Seasons are Hockey-Reference *end* years: 2027 = the 2026–27 season.
# Bump SEASON_END_YEAR and TRAIN_END each season; nothing else hardcodes a year.
# ---------------------------------------------------------------

import os
from pathlib import Path

# ── Seasons ───────────────────────────────────────────────────────
SEASON_END_YEAR = 2027   # season being predicted RIGHT NOW
TRAIN_START     = 2008   # first season of training data
TRAIN_END       = 2026   # last season with a complete Hart vote

# ── Paths ─────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).resolve().parent
DATA_RAW       = ROOT_DIR / "Data" / "Raw"
DATA_PROCESSED = ROOT_DIR / "Data" / "Processed"
ARTIFACTS_DIR  = ROOT_DIR / "Models" / "Artifacts"

TRAINING_CSV    = DATA_RAW / "nhl_historical_training.csv"
MODEL_REG_PATH  = ARTIFACTS_DIR / "hart_vote_reg_v2.pkl"
MODEL_TOP5_PATH = ARTIFACTS_DIR / "hart_top5_clf_v2.pkl"
FEATURES_PATH   = ARTIFACTS_DIR / "hart_features_v2.json"
BACKTEST_CSV    = ARTIFACTS_DIR / "hart_backtest_v2.csv"

# ── Model features (shared by training and live scoring) ─────────
# team_pts_pct = team points / (2 × team games): season-length invariant, so it
# means the same thing in a 48-game 2013, an 82-game season, and in November.
NUMERIC_FEATURES = [
    "Age", "GP", "G", "A", "PTS",
    "G_per_GP", "A_per_GP", "PTS_per_GP", "SOG_per_GP",
    "PPG", "PPG_per_GP",
    "team_pts_pct",
    "is_goalie",
    "PTS_share", "G_share",
]
CATEGORICAL_FEATURES = ["Pos"]

# PTS_share / G_share: his points (goals) as a share of the leader's, among the players being scored (one season's
# training rows, or this week's eligible pool on an 82-game pace), so the leader is 1.0. Added Dec 2026: tree models
# can't reward a stat past the highest levels in the training data, so McDavid's 73 points in 34 games (a ~176-point
# pace) counted the same as 55, and Draisaitl ranked above him on power-play goals and shots. A share is always
# within 0–1, and every past season had a leader at 1.0, so leading the league by a lot keeps counting
# (hart_common.add_leader_shares).

# Counting features scaled to an 82-game pace before live scoring. Rates aren't.
PACE_COLS = ["GP", "G", "A", "PTS", "PPG"]

# ── Training ──────────────────────────────────────────────────────
MIN_GP_TRAIN = 20        # full-season rows only

# The vote-share model (HistGradientBoostingRegressor) may only rise with these features, never fall. Added Dec 2026:
# the old GradientBoostingRegressor had McDavid's predicted share DROP as his points a game rose (0.221 at 1.7 → 0.195
# at 1.9), so a few points could swing the board (Aho 8 → 1 in Week 11 of 2026–27). Leave-one-season-out backtest,
# 19 seasons: winner No. 1 in 58% (was 37%), top 3 in 79% (63%), mean winner rank 2.58 (3.32), 3.05 of the top 5 in
# the model's top 5 (2.84). Default HGB settings, not tuned (smaller leaves backtested worse).
MONOTONIC_INCREASING = ["G", "A", "PTS", "G_per_GP", "A_per_GP", "PTS_per_GP", "PPG", "PPG_per_GP", "team_pts_pct",
                        "PTS_share", "G_share"]

# The board's score: SCORE_WEIGHTS = (vote share, min-max scaled; top-5 probability; win softmax). Until Dec 2026 it
# was (0.5, 0.4, 0.1) with a class_weight="balanced" top-5 classifier, which gave nearly everyone near the top (and
# almost every starting goalie) a 0.95-1.0 top-5 probability: 40% of the score that told them apart by nothing. With
# the share features that pushed 2-4 goalies into the weekly top 10. Unweighted classifier at 20%: LOSO backtest
# with the share features, winner No. 1 58%, top 3 79%, 3.21 of the top 5 in the top 5 (was 3.05), skater winners
# No. 1 in 11 of 17 (unchanged); the two goalie winners rank worse (Price 2015 No. 21, was No. 2, when the classifier
# propped up every goalie; Hellebuyck 2025 No. 10, was 13). There are no goalie-quality features.
TOP5_CLASS_WEIGHT = None
SCORE_WEIGHTS = (0.7, 0.2, 0.1)

# ── In-season scoring ─────────────────────────────────────────────
SEASON_GAMES        = 82
MIN_TEAM_GAME_SHARE = 0.60   # must have played ≥60% of his team's games

# Week-to-week smoothing (Dec 2026): the board ranks by SCORE_THIS_WEEK_WEIGHT × this week's score + the rest × last
# week's (by player_key; a player new to the pool, or traded, uses this week's alone). Replay of Weeks 5–11 of 2026–27:
# mean top-10 move 3.8 → 2.7 spots, largest 21 → 12. Each run's raw scores are saved in predictions/{season}/scores/
# (scores_hart_latest.csv); they become scores_hart_prev.csv only when the week advances, so a same-week rerun
# averages with the same last week.
SCORE_THIS_WEEK_WEIGHT = 0.5
SCORES_DIRNAME = "scores"

# ── Weekly board + publishing (publish/) ──────────────────────────
PREDICTIONS      = ROOT_DIR / "predictions"
CURRENT_PRED_DIR = PREDICTIONS / str(SEASON_END_YEAR)
CANDIDATES_CSV   = PREDICTIONS / "nhl_candidates.csv"   # pulled by stinger-assets' headshot sync
PAGES_DIR        = ROOT_DIR / "pages"                     # legacy Google Sheet feed
FONTS_DIR        = ROOT_DIR / "assets" / "fonts"

# 1080×1350 backgrounds. BOARD_BACKGROUND is generated by publish/make_ice_bg.py
# (original ice + honeycomb + rink markings; header band from HEADER_SOURCE). The bubble
# background, overlay and slot geometry come from publish/make_bubble_bg.py.
HEADER_SOURCE     = ROOT_DIR / "Hart_Trophy_bg.png"   # STINGER wordmark, bees, title, rule line
BOARD_BACKGROUND  = ROOT_DIR / "Hart_Ice_bg.png"
BUBBLE_BACKGROUND = ROOT_DIR / "Hart_Bubble_bg.png"
BUBBLE_OVERLAY    = ROOT_DIR / "Hart_Bubble_overlay.png"
BUBBLE_SLOTS      = ROOT_DIR / "assets" / "bubble_slots.json"

# Sibling repo with headshots/logos. CI checks it out and sets the env var.
STINGER_ASSETS_DIR = Path(os.environ.get("STINGER_ASSETS_DIR", str(ROOT_DIR.parent / "stinger-assets")))

TOP_N            = 10
BOARD_DEPTH      = 30        # saved board depth; everyone on it is a headshot candidate
BUBBLE_RANKS     = (11, 15)  # inclusive; the "On the Bubble" slide

# ── Weekly reel (publish/render_reel.py, ported from nfl-awards-predictor) ──
# One story per week as a silent 1080×1920 MP4 plus a narration script Jeff records himself.
REEL_MODEL     = "claude-opus-5-5"   # narration script (chips stay on Haiku)
REEL_SIZE      = (1080, 1920)
REEL_FPS       = 30
# (scene, start s, end s). The script's beats are labelled with these windows, so they stay in sync.
# Reworked Nov 2026 for retention (the first reel held viewers ~6 of 27 s): 20 s, hook drawn on frame 0, ends on a
# comment question. Same shape as the NBA and NFL reels.
REEL_SCENES    = (("hook", 0, 3), ("proof", 3, 13), ("context", 13, 16), ("ask", 16, 20))
REEL_HOLD_S    = 1         # last frame held so a slightly long voiceover isn't cut off
REEL_SAFE_TOP    = 250     # px kept clear of the platform UI (top bar)
REEL_SAFE_BOTTOM = 400     # px kept clear at the bottom (caption, buttons)
REEL_SAFE_LEFT   = 60
REEL_SAFE_RIGHT  = 120     # Instagram's like/comment/share column
REEL_WORDS     = (40, 50)  # narration length across all four beats
REEL_PROOF_MAX_WORDS = 26  # the proof beat: short sentences, one fact each (a 31-word NBA proof read as wordy)
REEL_WPS       = 3.0       # speaking pace for each beat's word target
REEL_HOOK_MAX_WORDS = 10   # the first beat: one natural sentence, no "No." ("Kirill Kaprizov jumped from 15 to 3 in one week.")
REEL_ASK_MAX_WORDS  = 14   # the last beat: one comment question
REEL_TOP_SPOTS = 5         # "top 5" for the climber and drop stories
REEL_MIN_CLIMB = 2         # spots gained to count as a top-5 climber
REEL_MIN_DROP  = 3         # spots lost by a former top-5 player to count as a drop
REEL_LOOKBACK_WEEKS = 3    # the "then" in then-vs-now: up to this many weeks back (or the path hook's week)
# What drove the move, told to the script (reel_script.story_frame): a rate (stats.rate_cols: points/goals/assists a
# game, or a goalie's save % and GAA) that moved at least its REEL_FLAT_STATS amount (absolute; lower GAA is better)
# with his rank makes it his own production; otherwise a team points % in the window at least REEL_TEAM_SWING above
# (or below) its rate before the window, over 3+ team games, makes it the team. 2027 Week 8: Kaprizov's assists a
# game .75 -> 1.00 is his own production.
REEL_FLAT_STATS = {"ppg": 0.15, "gpg": 0.10, "apg": 0.10, "save_pct": 0.005, "gaa": 0.25}
REEL_TEAM_SWING = 0.25
# Players fans know by a short name: saying it counts as saying the full name (accents don't matter).
REEL_NICKNAMES: dict = {}
ARCHIVES_TO_KEEP = 4

# ── Board checks (checks/) ────────────────────────────────────────
# Three guardrails run after scoring and before anything publishes (chips, graphics, legacy feed, commit, reel),
# added Nov 2026 after MLB's 2026 board missed Pete Crow-Armstrong (the eventual unanimous MVP) until Aug 5: an
# exclusion bug plus stale data that nothing noticed. Port of nfl/nba-awards-predictor's checks. A FAIL stops the
# publish steps; WARNs are listed for review and never block. Outputs: predictions/{season}/checks/.
# `--skip-checks` is for local runs only. The independent source is the NHL's own API (the model reads
# Hockey-Reference).
CHECKS_DIRNAME = "checks"
CHECKS_CACHE   = DATA_RAW / "checks_cache"   # independent-source responses, per fetch date (gitignored)

# 1. Freshness: stats_through (Hockey-Reference's schedule) may trail the last date whose regular-season games are
# all final on the NHL's scoreboard by at most this many days; and the stats must change once newer games are final.
FRESHNESS_MAX_LAG_DAYS      = 1
FRESHNESS_SCOREBOARD_URL    = "https://api-web.nhle.com/v1/score/{iso_date}"
FRESHNESS_LOOKBACK_DAYS     = 14   # covers the All-Star / international break
FRESHNESS_FALLBACK_MAX_DAYS = 5    # scoreboard down: WARN if stats_through is older than this (wall clock)
FRESHNESS_CROSSCHECK_GAMES  = 1    # WARN if the NHL shows this many more games for most matched leaders

# 2. Exclusions: every player dropped from the pool is logged with the rule. Configured: MIN_TEAM_GAME_SHARE, this
# list (player_key -> reason; Hockey-Reference tables have no player id), repeated header / league-average rows, and
# goalies' rows on the skaters page (their row comes from the goalies page). Anything else (a standings join miss,
# a goalie missing from the goalies page) is flagged, and FAILs for a player on last week's board.
EXCLUDE_PLAYERS: dict = {}

# 3. Coverage: top COVERAGE_TOP_N in points and goals (skaters) and save % (goalies with at least
# COVERAGE_GOALIE_MIN_GP_SHARE of the most games any goalie has played; it scales through the season) from the NHL
# stats API, matched to the model's pool by name + team.
COVERAGE_SKATER_URL = ("https://api.nhle.com/stats/rest/en/skater/summary?limit={limit}"
                       "&sort=%5B%7B%22property%22:%22{sort}%22,%22direction%22:%22DESC%22%7D%5D"
                       "&cayenneExp=seasonId={season_id}%20and%20gameTypeId=2")
COVERAGE_GOALIE_URL = ("https://api.nhle.com/stats/rest/en/goalie/summary?limit=-1"
                       "&cayenneExp=seasonId={season_id}%20and%20gameTypeId=2")
COVERAGE_FETCH_LIMIT = 50
COVERAGE_STATS = {                 # stat: (label, source, field)
    "points":   ("Points", "skater", "points"),
    "goals":    ("Goals", "skater", "goals"),
    "save_pct": ("Save %", "goalie", "savePct"),
}
COVERAGE_GOALIE_MIN_GP_SHARE = 0.60
COVERAGE_TOP_N     = 5
# WARN when a leader is in the pool but ranked below this, per stat; None = presence only (FAIL/RULE, never WARN).
# Set Nov 2026 from 19 finished seasons (2008-2026): rank 15 for every stat warned every season (5 a season; goal
# scorers on weak teams and goalies, which the model has no quality features for, rank low); points at 15 with goals
# and save % presence-only warned in 6 of 19 seasons, 0.37 a season (e.g. St. Louis 2013, points leader at No. 43).
COVERAGE_WARN_RANK = {"points": 15, "goals": None, "save_pct": None}
COVERAGE_TEAM_CODES = {"VGK": "VEG"}   # NHL API -> Hockey-Reference
COVERAGE_ALIASES: dict = {}            # NHL API name -> Hockey-Reference name
CHECKS_USER_AGENT  = "awards-checks/1.0 (python-requests; weekly, a few requests)"
CHECKS_REQUEST_GAP_S = 1.0
CHECKS_TIMEOUT_S     = 20
