"""Tests for the promoted-team features in src/experiment_promoted.py (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from src import experiment_promoted as ep


def games(league, season, pairs):
    return pd.DataFrame([{"League": league, "Season": season, "HomeTeam": h, "AwayTeam": a, "FTHG": hg, "FTAG": ag}
                         for h, a, hg, ag in pairs])


def test_promoted_team_gets_last_seasons_second_division_record():
    top = pd.concat([games("E0", "1516", [("A", "B", 1, 0), ("B", "C", 2, 2)]),
                     games("E0", "1617", [("A", "B", 1, 1), ("P", "A", 0, 2)])])
    lower = games("E1", "1516", [("P", "Q", 3, 0), ("Q", "P", 1, 1)])  # P: 4 pts in 2 games, Q: 1 pt
    pf = ep.promoted_features(top, lower).set_index(["Season", "team"])
    assert pf.loc[("1617", "P"), "promoted"] == 1.0
    assert pf.loc[("1617", "P"), "promoted_lower_ppg"] == pytest.approx(2.0 - 1.25)  # 2 ppg vs division mean 1.25
    assert pf.loc[("1617", "P"), "promoted_lower_gd"] == pytest.approx(1.5)
    assert pf.loc[("1617", "A"), ["promoted", "promoted_lower_ppg"]].tolist() == [0.0, 0.0]
    assert np.isnan(pf.loc[("1516", "A"), "promoted"])  # first season: previous one unknown


def test_previous_season_code():
    assert ep.previous("2425") == "2324" and ep.previous("1516") == "1415"
