"""
nhl_train_v2.py

Trains the two Hart models on Data/Raw/nhl_historical_training.csv:
  - HistGradientBoostingRegressor on vote_share, monotonic in MONOTONIC_INCREASING
                                              → Models/Artifacts/hart_vote_reg_v2.pkl
  - LogisticRegression on is_top5             → Models/Artifacts/hart_top5_clf_v2.pkl

Evaluation is leave-one-season-out: for each season, fit on every other season,
score it, and report where the actual winner and top 5 landed on the blended
board (hart_common.hart_scores). Seasons are never split randomly. The shipped
models are then fit on ALL seasons TRAIN_START..TRAIN_END.

Run:
    python Models/nhl_train_v2.py                 # backtest + fit + save
    python Models/nhl_train_v2.py --no-backtest   # fit + save only
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hart_common import add_leader_shares, engineer_features, feature_frame, hart_scores
from config import (
    ARTIFACTS_DIR, BACKTEST_CSV, CATEGORICAL_FEATURES, FEATURES_PATH, MIN_GP_TRAIN, MONOTONIC_INCREASING,
    MODEL_REG_PATH, MODEL_TOP5_PATH, NUMERIC_FEATURES, ROOT_DIR, SCORE_WEIGHTS, TOP5_CLASS_WEIGHT, TRAIN_END,
    TRAIN_START, TRAINING_CSV,
)

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------
# LOAD DATA
# ---------------------------------------------
def load_training() -> pd.DataFrame:
    df = pd.read_csv(TRAINING_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    for col in ["VotePoints", "vote_share", "vote_rank", "is_winner", "is_top5", "team_pts_pct"]:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' not in {TRAINING_CSV.name}. "
                             "Re-run Models/nhl_historical.py.")

    df["Season"] = pd.to_numeric(df["Season"], errors="coerce").astype(int)
    df = df[df["Season"].between(TRAIN_START, TRAIN_END)]
    df = engineer_features(df)
    df = df[df["GP"].fillna(0) >= MIN_GP_TRAIN].copy()

    df["vote_share"] = pd.to_numeric(df["vote_share"], errors="coerce").fillna(0)
    df["is_top5"] = pd.to_numeric(df["is_top5"], errors="coerce").fillna(0).astype(int)

    # Only seasons that actually have a vote
    voted = df.groupby("Season")["vote_share"].sum()
    df = df[df["Season"].isin(voted[voted > 0].index)]
    # Leader shares among each season's training rows (live: among the eligible pool).
    return add_leader_shares(df, by="Season").reset_index(drop=True)


# ---------------------------------------------
# MODELS
# ---------------------------------------------
def make_models() -> tuple[Pipeline, Pipeline]:
    def preprocessor(dense: bool = False):
        return ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense))]),
             CATEGORICAL_FEATURES),
        ], remainder="drop")

    # Monotonic constraints are keyed by the preprocessor's output names ("num__PTS"), so it outputs a
    # DataFrame. The scaler keeps order, so "rises with num__PTS" means "rises with PTS".
    # early_stopping=False: with "auto" it would hold out a random 10% (mixing seasons) once rows pass 10,000.
    reg = Pipeline([("preprocessor", preprocessor(dense=True).set_output(transform="pandas")),
                    ("regressor", HistGradientBoostingRegressor(
                        learning_rate=0.05, max_iter=300, max_depth=3, early_stopping=False, random_state=42,
                        monotonic_cst={f"num__{f}": 1 for f in MONOTONIC_INCREASING}))])
    clf = Pipeline([("preprocessor", preprocessor()),
                    ("clf", LogisticRegression(max_iter=1000, class_weight=TOP5_CLASS_WEIGHT))])
    return reg, clf


def fit(df: pd.DataFrame) -> tuple[Pipeline, Pipeline]:
    reg, clf = make_models()
    X = feature_frame(df)
    reg.fit(X, df["vote_share"])
    clf.fit(X, df["is_top5"])
    return reg, clf


# ---------------------------------------------
# LEAVE-ONE-SEASON-OUT BACKTEST
# ---------------------------------------------
def backtest(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season in sorted(df["Season"].unique()):
        train, test = df[df["Season"] != season], df[df["Season"] == season].copy()
        reg, clf = fit(train)
        X = feature_frame(test)
        test["score"] = hart_scores(reg.predict(X), clf.predict_proba(X)[:, 1])["final"]
        test = test.sort_values("score", ascending=False).reset_index(drop=True)
        test["model_rank"] = test.index + 1

        real = test[test["vote_share"] > 0].sort_values("vote_share", ascending=False)
        top5 = real.head(5)
        winner = real.iloc[0]
        rows.append({
            "season": int(season),
            "winner": winner["Player"],
            "winner_rank": int(winner["model_rank"]),
            "top5_in_top5": int((top5["model_rank"] <= 5).sum()),
            "top5_in_top10": int((top5["model_rank"] <= 10).sum()),
            "model_top3": ", ".join(test.head(3)["Player"]),
        })
        print(f"  {season}: winner {winner['Player']} ranked #{rows[-1]['winner_rank']}")
    return pd.DataFrame(rows)


def summarize(bt: pd.DataFrame) -> dict:
    return {
        "seasons": len(bt),
        "winner_rank1_pct": round(float((bt["winner_rank"] == 1).mean()), 3),
        "winner_top3_pct": round(float((bt["winner_rank"] <= 3).mean()), 3),
        "winner_rank_mean": round(float(bt["winner_rank"].mean()), 2),
        "top5_in_top5_mean": round(float(bt["top5_in_top5"].mean()), 2),
        "top5_in_top10_mean": round(float(bt["top5_in_top10"].mean()), 2),
    }


# ---------------------------------------------
# MAIN
# ---------------------------------------------
def train_models(run_backtest: bool = True):
    df = load_training()
    seasons = sorted(int(s) for s in df["Season"].unique())
    print(f"[INFO] {len(df):,} player-seasons (GP >= {MIN_GP_TRAIN}), seasons {seasons[0]}–{seasons[-1]}")
    cov = df.loc[df["vote_share"] > 0, "team_pts_pct"].notna().mean()
    print(f"[INFO] team_pts_pct coverage among vote-getters: {cov:.1%}")

    summary = None
    if run_backtest:
        print("[INFO] Leave-one-season-out backtest...")
        bt = backtest(df)
        bt.to_csv(BACKTEST_CSV, index=False)
        summary = summarize(bt)
        print("\n" + bt.to_string(index=False))
        print(f"\n[METRIC] {summary}")
        print(f"[INFO] Backtest → {BACKTEST_CSV}")

    print(f"[INFO] Fitting shipped models on all {len(seasons)} seasons...")
    reg, clf = fit(df)
    joblib.dump(reg, MODEL_REG_PATH)
    joblib.dump(clf, MODEL_TOP5_PATH)

    features_info = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "trained_seasons": seasons,
        "evaluation": "leave-one-season-out over trained_seasons",
        "backtest_summary": summary,
        "targets": {"regression": "vote_share", "classification": "is_top5"},
        "monotonic_increasing": MONOTONIC_INCREASING,
        "top5_class_weight": TOP5_CLASS_WEIGHT,
        "score_weights": list(SCORE_WEIGHTS),
        "models": {
            "regression_model_path": MODEL_REG_PATH.relative_to(ROOT_DIR).as_posix(),
            "top5_classifier_path": MODEL_TOP5_PATH.relative_to(ROOT_DIR).as_posix(),
        },
    }
    FEATURES_PATH.write_text(json.dumps(features_info, indent=2))
    print(f"[INFO] Saved {MODEL_REG_PATH.name}, {MODEL_TOP5_PATH.name}, {FEATURES_PATH.name}")
    print("[DONE] v2 training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-backtest", action="store_true", help="skip the leave-one-season-out backtest")
    train_models(run_backtest=not parser.parse_args().no_backtest)
