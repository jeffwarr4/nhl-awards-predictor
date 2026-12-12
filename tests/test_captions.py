"""caption_problems: No. 1 named first, only No. 1 "leads", full names (Week 11 2026-27 caption)."""
import pandas as pd

from publish.generate_captions import caption_problems

BOARD = pd.DataFrame({
    "rank": [1, 2, 3, 8, 11],
    "player_name": ["Sebastian Aho", "Kirill Kaprizov", "Connor McDavid", "Kyle Connor", "Jason Robertson"],
})


def test_week11_caption_fails():
    p = caption_problems("McDavid leads at 70 points (2.12/GP, +33), with Kaprizov (51 pts) and Aho (41) "
                         "chasing. No. 11 Jason Robertson is knocking hard.", BOARD)
    text = " ".join(p)
    assert "Start with the No. 1 player, Sebastian Aho" in text
    assert "Connor McDavid leads, but he isn't No. 1" in text
    assert "Connor McDavid's full name" in text


def test_good_caption_passes():
    assert caption_problems("Sebastian Aho is No. 1 on our board, with Carolina at 23-4-3. Connor McDavid "
                            "leads our board in points with 70, and Kirill Kaprizov sits close behind. "
                            "No. 11 Jason Robertson has 38 points.", BOARD) == []


def test_no1_may_lead():
    assert caption_problems("Sebastian Aho leads our board again. Connor McDavid has 70 points.", BOARD) == []


def test_other_leader_flagged():
    assert any("Kirill Kaprizov tops" in p for p in
               caption_problems("Sebastian Aho is No. 1. Kirill Kaprizov tops the league in goals.", BOARD))


def test_connor_in_mcdavid_is_not_kyle_connor():
    assert caption_problems("Sebastian Aho is No. 1, ahead of Connor McDavid.", BOARD) == []
    assert any("Kyle Connor's full name" in p for p in
               caption_problems("Sebastian Aho is No. 1, ahead of Connor McDavid. Kyle trails Connor.", BOARD))
