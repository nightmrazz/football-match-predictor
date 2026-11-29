"""Tests for the Dixon-Coles matrix, rho fitting and season-progress feature (no download needed)."""

import numpy as np
import pandas as pd
import pytest

from src import experiment_improvements as ei
from src import train_goals_model as tg


def test_rho_zero_is_the_independent_poisson_matrix():
    np.testing.assert_allclose(ei.dixon_coles_matrix(1.4, 1.1, 0.0), tg.score_matrix(1.4, 1.1))


def test_negative_rho_adds_low_scoring_draws():
    plain, dc = ei.dixon_coles_matrix(1.3, 1.0, 0.0), ei.dixon_coles_matrix(1.3, 1.0, -0.1)
    assert dc.sum() == pytest.approx(1.0)
    assert dc[0, 0] > plain[0, 0] and dc[1, 1] > plain[1, 1] and dc[1, 0] < plain[1, 0]


def test_fit_rho_recovers_the_sign_of_simulated_data():
    rng = np.random.default_rng(0)
    lam_h, lam_a = np.full(20000, 1.4), np.full(20000, 1.1)
    m = ei.dixon_coles_matrix(1.4, 1.1, -0.12).ravel()
    cells = rng.choice(m.size, size=20000, p=m)
    hg, ag = np.divmod(cells, tg.MAX_GOALS + 1)
    assert ei.fit_rho(lam_h, lam_a, hg, ag) == pytest.approx(-0.12, abs=0.04)


def test_season_games_counts_earlier_matches_in_the_same_season_only():
    m = pd.DataFrame({"match_id": [1, 2, 3], "League": "E0", "Season": ["2425", "2425", "2526"],
                      "Date": pd.to_datetime(["2024-08-10", "2024-08-17", "2025-08-16"]),
                      "HomeTeam": ["A", "B", "A"], "AwayTeam": ["B", "A", "B"]})
    s = ei.season_games(m).set_index("match_id")
    assert s.loc[1].tolist() == [0, 0] and s.loc[2].tolist() == [1, 1] and s.loc[3].tolist() == [0, 0]
