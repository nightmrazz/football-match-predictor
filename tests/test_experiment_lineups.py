"""Tests for the line-up features in src/experiment_lineups.py (synthetic data, no download needed)."""

import pandas as pd
import pytest

from src import experiment_lineups as el

SQUAD = list(range(1, 15))  # player ids; 1 is the usual goalkeeper, 12 the backup


def make_season(n_matches=8, absent_in_last=(), backup_gk_last=False, extra_shot_last=False):
    """Team A plays n matches against B. Player 9 scores all of A's xG (0.5 per match)."""
    matches, lineups, shots = [], [], []
    for k in range(n_matches):
        mid = 100 + k
        matches.append({"match_id": mid, "Date": f"2015-08-{k + 1:02d}", "home_team": "A", "away_team": "B"})
        starters = [p for p in SQUAD[:11] if not (k == n_matches - 1 and p in absent_in_last)]
        if k == n_matches - 1 and backup_gk_last:
            starters = [12 if p == 1 else p for p in starters]
        for p in SQUAD:
            on = p in starters
            lineups.append({"match_id": mid, "team": "A", "player_id": p, "player": str(p), "starter": on,
                            "minutes": 90.0 if on else 0.0, "goalkeeper": on and p in (1, 12)})
        for p in range(101, 112):
            lineups.append({"match_id": mid, "team": "B", "player_id": p, "player": str(p), "starter": True,
                            "minutes": 90.0, "goalkeeper": p == 101})
        shots.append({"match_id": mid, "team": "A", "player_id": 9, "xg": 0.5, "goal": False, "penalty": False})
        if k == n_matches - 1 and extra_shot_last:
            shots.append({"match_id": mid, "team": "A", "player_id": 9, "xg": 3.0, "goal": True, "penalty": False})
    return pd.DataFrame(matches), pd.DataFrame(lineups), pd.DataFrame(shots)


def last_row(n=8, **kw):
    tf = el.team_match_features(*make_season(n, **kw))
    return tf[(tf["team"] == "A") & (tf["match_id"] == 100 + n - 1)].iloc[0]


def test_full_strength_team_has_nothing_absent():
    row = last_row()
    assert row["absent_xg_share"] == 0 and row["absent_minutes_share"] == 0 and row["gk_changed"] == 0


def test_missing_top_scorer_counts_all_his_xg():
    row = last_row(absent_in_last=(9,))
    assert row["absent_xg_share"] == pytest.approx(1.0)
    assert row["absent_minutes_share"] == pytest.approx(1 / 11)


def test_backup_goalkeeper_is_flagged():
    assert last_row(backup_gk_last=True)["gk_changed"] == 1.0


def test_match_result_never_enters_its_own_features():
    # A huge extra shot in the last match must not change that match's features (only later ones).
    plain, with_shot = last_row(), last_row(extra_shot_last=True)
    for col in el.LINEUP_COLS + el.REAL_XG_COLS:
        assert plain[col] == with_shot[col]


def test_features_need_enough_history():
    tf = el.team_match_features(*make_season(8))
    early = tf[(tf["team"] == "A") & (tf["history"] < el.MIN_HISTORY)]
    assert early["absent_xg_share"].isna().all()


def test_real_xg_form_uses_previous_matches_only():
    row = last_row()
    assert row["sb_xg_for_5"] == pytest.approx(0.5)  # the last five earlier matches each had 0.5 xG
