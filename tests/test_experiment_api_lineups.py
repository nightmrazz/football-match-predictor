"""Tests for the API-Football line-up features (synthetic data, no download or key needed)."""

import pandas as pd
import pytest

from src import experiment_api_lineups as ea

TEAM, OPP = 1, 2
SQUAD = list(range(100, 114))  # 100 is the usual goalkeeper, 113 the backup


def make(n=8, last_xi=None, last_injured=()):
    fixtures, starters, injuries = [], [], []
    for k in range(n):
        fid = 1000 + k
        fixtures.append({"fixture": fid, "kickoff": k * 86400, "home_id": TEAM, "away_id": OPP})
        xi = last_xi if (k == n - 1 and last_xi is not None) else SQUAD[:11]
        for p in xi:
            starters.append({"fixture": fid, "team_id": TEAM, "player_id": p, "gk": p in (100, 113)})
        for p in range(200, 211):
            starters.append({"fixture": fid, "team_id": OPP, "player_id": p, "gk": p == 200})
    for p in last_injured:
        injuries.append({"fixture": 1000 + n - 1, "team_id": TEAM, "player_id": p})
    return pd.DataFrame(fixtures), pd.DataFrame(starters), pd.DataFrame(injuries, columns=["fixture", "team_id", "player_id"])


def last(n=8, **kw):
    tf = ea.team_features(*make(n, **kw))
    return tf[(tf["team_id"] == TEAM) & (tf["fixture"] == 1000 + n - 1)].iloc[0]


def test_usual_eleven_has_nothing_absent():
    row = last()
    assert row["absent_start_share"] == 0 and row["gk_changed"] == 0 and row["injured_regulars"] == 0


def test_three_changes_and_backup_goalkeeper():
    xi = [113] + SQUAD[1:8] + [110, 111, 112]  # backup keeper; regulars 108 and 109 replaced by 111, 112
    row = last(last_xi=xi)
    assert row["gk_changed"] == 1.0
    assert row["absent_start_share"] == pytest.approx(3 / 11)  # 100, 108, 109 out of the usual eleven


def test_only_injured_regulars_count():
    row = last(last_xi=SQUAD[:10] + [111], last_injured=(110, 112, 113))  # 110 is a regular, 112/113 never started
    assert row["injured_regulars"] == 1.0


def test_features_need_enough_history():
    tf = ea.team_features(*make(8))
    early = tf[(tf["team_id"] == TEAM) & (tf["history"] < ea.MIN_HISTORY)]
    assert early["absent_start_share"].isna().all()


def test_api_season_codes_match_ours():
    assert ea.our_season(2022) == "2223" and ea.our_season(2024) == "2425"
