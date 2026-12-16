"""Leader shares (PTS_share, G_share) and the score blend (SCORE_WEIGHTS)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Models"))
import config  # noqa: E402
from hart_common import add_leader_shares, hart_scores  # noqa: E402


def test_pool_shares_leader_is_one():
    df = pd.DataFrame({"PTS": [73, 59, 0], "G": [21, 29, 0]})
    out = add_leader_shares(df)
    assert list(out["PTS_share"].round(3)) == [1.0, 0.808, 0.0]
    assert list(out["G_share"].round(3)) == [0.724, 1.0, 0.0]


def test_shares_by_season():
    df = pd.DataFrame({"Season": [2023, 2023, 2024, 2024], "PTS": [150, 75, 100, 100], "G": [60, 30, 0, 0]})
    out = add_leader_shares(df, by="Season")
    assert list(out["PTS_share"]) == [1.0, 0.5, 1.0, 1.0]
    assert out.loc[2:, "G_share"].isna().all()          # nobody scored: no share (the imputer fills it)


def test_all_zero_pool_gives_nan_not_error():
    out = add_leader_shares(pd.DataFrame({"PTS": [0, 0], "G": [0, 0]}))
    assert out["PTS_share"].isna().all()


def test_share_features_are_model_features_and_monotonic():
    for f in ("PTS_share", "G_share"):
        assert f in config.NUMERIC_FEATURES and f in config.MONOTONIC_INCREASING


def test_blend_uses_score_weights():
    vs, t5 = np.array([0.3, 0.1, 0.0]), np.array([1.0, 0.5, 0.0])
    s = hart_scores(vs, t5)
    w = config.SCORE_WEIGHTS
    assert sum(w) == pytest.approx(1.0)
    expected = w[0] * s["vote_share_scaled"] + w[1] * t5 + w[2] * s["win_prob"]
    assert np.allclose(s["final"], expected)
