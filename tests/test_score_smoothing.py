"""Week-to-week smoothing (scores/): roll only when the week advances; average with last week by player_key."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Models"))
import nhl_predict_current as pc  # noqa: E402


def write(path, keys, scores, week):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"player_key": keys, "raw_score": scores, "week": week}).to_csv(path, index=False)


def test_smooth_averages_and_keeps_new_players():
    raw = pd.Series([0.9, 0.6, 0.5])
    keys = pd.Series(["aho_car", "mcdavid_edm", "new_guy_sjs"])
    out = pc.smooth(raw, keys, {"aho_car": 0.5, "mcdavid_edm": 0.8}, weight=0.5)
    assert list(out.round(3)) == [0.7, 0.7, 0.5]


def test_roll_only_when_week_advances(tmp_path):
    write(tmp_path / "scores_hart_latest.csv", ["a"], [0.4], 11)
    pc.roll_scores(tmp_path, 11)                       # same-week rerun: no roll
    assert not (tmp_path / "scores_hart_prev.csv").exists()
    pc.roll_scores(tmp_path, 12)                       # new week: latest becomes prev
    assert pc.load_prev_scores(tmp_path, 12) == {"a": pytest.approx(0.4)}


def test_prev_from_same_or_later_week_ignored(tmp_path):
    write(tmp_path / "scores_hart_prev.csv", ["a"], [0.4], 12)
    assert pc.load_prev_scores(tmp_path, 12) == {}
    assert pc.load_prev_scores(tmp_path / "missing", 12) == {}


def test_save_scores_writes_raw(tmp_path):
    scored = pd.DataFrame({"player_key": ["a", "b"], "Hart_FinalScore_Raw": [0.81234567, 0.5],
                           "Hart_FinalScore": [0.7, 0.6]})
    pc.save_scores(tmp_path, scored, 13)
    s = pd.read_csv(tmp_path / "scores_hart_latest.csv")
    assert list(s["raw_score"]) == [0.812346, 0.5] and set(s["week"]) == {13}
