"""Tests for src/export_web.py: the website must predict exactly what the CLI predicts."""

import numpy as np
import pytest

from src import predict as pr
from src import train_goals_model as tg
from src.data_loader import PROCESSED_FILE, load_processed
from src.export_web import build_export, web_predict
from src.feature_engineering import PER_TEAM_FEATURES
from src.final_evaluation import FINAL_GOALS_FILE


def test_web_math_matches_score_matrix_functions():
    # A model with zero weights predicts exp(intercept) goals whatever the features are.
    n = 2 * len(PER_TEAM_FEATURES)
    side = lambda b: {"median": [0.0] * n, "mean": [0.0] * n, "scale": [1.0] * n, "coef": [0.0] * n, "intercept": b}
    export = {
        "max_goals": 10,
        "model": {"home": side(np.log(1.6)), "away": side(np.log(1.1))},
        "teams": {"A": {"home": [None] * len(PER_TEAM_FEATURES)}, "B": {"away": [1.0] * len(PER_TEAM_FEATURES)}},
    }
    out = web_predict(export, "A", "B")
    assert out["expected_goals"] == pytest.approx((1.6, 1.1))
    expected = tg.outcome_probabilities(tg.score_matrix(1.6, 1.1))
    np.testing.assert_allclose(out["probabilities"], expected, atol=1e-12)


needs_models = pytest.mark.skipif(not (PROCESSED_FILE.exists() and FINAL_GOALS_FILE.exists()),
                                  reason="run the data pipeline and `python -m src.final_evaluation` first")


@pytest.fixture(scope="module")
def export_and_matches():
    matches = load_processed()
    return build_export(matches, tg.load_goals_artifact(FINAL_GOALS_FILE)), matches


@needs_models
def test_every_team_has_home_and_away_vectors(export_and_matches):
    export, _ = export_and_matches
    listed = {t for lg in export["leagues"].values() for t in lg["teams"]}
    assert listed == set(export["teams"])
    for team in export["teams"].values():
        assert len(team["home"]) == len(team["away"]) == len(export["features"])


@needs_models
def test_website_predictions_equal_cli_predictions(export_and_matches):
    export, matches = export_and_matches
    rng = np.random.default_rng(0)
    for league in export["leagues"].values():
        for _ in range(4):
            home, away = rng.choice(league["teams"], size=2, replace=False)
            web = web_predict(export, home, away)
            cli = pr.predict_match(home, away, matches=matches)
            np.testing.assert_allclose(web["probabilities"], cli.probabilities, atol=1e-5)
            np.testing.assert_allclose(web["expected_goals"], cli.expected_goals, atol=1e-5)
