"""Tests for the helpers of the five-league experiment (no download needed)."""

import pandas as pd
import pytest

from src import experiment_leagues as el


def test_shared_team_name_across_leagues_is_refused():
    ok = pd.DataFrame({"League": ["E0", "D1"], "HomeTeam": ["Arsenal", "Bayern Munich"], "AwayTeam": ["Chelsea", "Dortmund"]})
    el.check_team_names_unique(ok)
    clash = pd.DataFrame({"League": ["E0", "D1"], "HomeTeam": ["Arsenal", "Arsenal"], "AwayTeam": ["Chelsea", "Dortmund"]})
    with pytest.raises(ValueError, match="Arsenal"):
        el.check_team_names_unique(clash)


def test_league_indicators_are_one_hot():
    out = el.with_league_ids(pd.DataFrame({"League": ["E0", "SP1", "D1", "I1", "F1"]}))
    assert (out[el.LEAGUE_IDS].sum(axis=1) == 1).all()
    assert out.loc[2, "league_D1"] == 1.0 and out.loc[2, "league_E0"] == 0.0
