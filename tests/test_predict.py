"""Tests for the prediction interface (src/predict.py) and single-fixture features."""

import numpy as np
import pandas as pd
import pytest

from src import predict as pr
from src.data_loader import PROCESSED_FILE, load_processed
from src.feature_engineering import ALL_FEATURE_COLUMNS, build_features, features_for_fixture
from src.final_evaluation import FINAL_CLASSIFIER_FILE, FINAL_GOALS_FILE
from tests.test_feature_engineering import XG_COEFS, random_season

# --------------------------------------------------------------------------- fixture features (no real data needed)


@pytest.mark.parametrize("match_index", [10, 35, 59])
def test_fixture_features_equal_training_features(match_index):
    # Predicting a match that really happened must use exactly the features the models were trained with.
    matches = random_season()
    expected = build_features(matches, XG_COEFS).set_index("match_id").loc[match_index, ALL_FEATURE_COLUMNS].astype(float)
    m = matches.loc[match_index]
    got = features_for_fixture(matches, m["HomeTeam"], m["AwayTeam"], m["Date"], XG_COEFS).iloc[0]
    pd.testing.assert_series_equal(got, expected, check_names=False)


def test_fixture_features_ignore_matches_on_or_after_the_date():
    matches = random_season()
    date = matches.loc[30, "Date"]
    full = features_for_fixture(matches, "T0", "T1", date, XG_COEFS)
    truncated = features_for_fixture(matches[matches["Date"] < date], "T0", "T1", date, XG_COEFS)
    pd.testing.assert_frame_equal(full, truncated)


def test_resolve_team_is_case_insensitive_and_suggests_names():
    teams = ["Man City", "Man United", "Arsenal"]
    assert pr.resolve_team("arsenal", teams) == "Arsenal"
    with pytest.raises(pr.PredictionError, match="Did you mean: Man United"):
        pr.resolve_team("Man Utd", teams)
    with pytest.raises(pr.PredictionError, match="not in the data"):
        pr.resolve_team("PSG", teams)


# --------------------------------------------------------------------------- real data + final models

needs_models = pytest.mark.skipif(
    not (PROCESSED_FILE.exists() and FINAL_GOALS_FILE.exists() and FINAL_CLASSIFIER_FILE.exists()),
    reason="run the data pipeline and `python -m src.final_evaluation` first")


@pytest.fixture(scope="module")
def matches():
    return load_processed()


@needs_models
def test_prediction_output_is_valid(matches):
    p = pr.predict_match("Arsenal", "Chelsea", matches=matches)
    for proba in (p.probabilities, p.classifier_probabilities):
        assert proba.shape == (3,) and np.isclose(proba.sum(), 1) and (proba >= 0).all()
    assert all(g > 0 for g in p.expected_goals)
    probs = [s[2] for s in p.top_scores]
    assert probs == sorted(probs, reverse=True) and len(p.top_scores) == 5


@needs_models
@pytest.mark.parametrize("home, away, message", [
    ("Barcelona", "PSG", "not in the data"),
    ("Arsenal", "arsenal", "must be different"),
    ("Arsenal", "Barcelona", "different leagues"),
])
def test_invalid_requests_raise_clear_errors(matches, home, away, message):
    with pytest.raises(pr.PredictionError, match=message):
        pr.predict_match(home, away, matches=matches)


@needs_models
def test_unknown_team_cli_exit_code(capsys):
    assert pr.main(["--home", "Barcelona", "--away", "PSG"]) == 2
    assert "not in the data" in capsys.readouterr().err


@needs_models
def test_warnings_for_stale_teams_and_in_sample_dates(matches):
    # Before 2026-27, Hull's last Premier League season was 2016-17. A fixed date keeps this
    # test stable as new seasons are added (Hull were promoted again in 2026-27).
    stale = pr.predict_match("Hull", "Arsenal", date="2026-08-01", matches=matches)
    assert any("out of date" in w for w in stale.warnings)
    in_sample = pr.predict_match("Arsenal", "Chelsea", date="2020-01-01", matches=matches)
    assert any("training period" in w for w in in_sample.warnings)
    out_of_sample = pr.predict_match("Arsenal", "Chelsea", date="2026-01-01", matches=matches)
    assert not any("training period" in w for w in out_of_sample.warnings)


@needs_models
def test_retrospective_prediction_shows_actual_result(matches):
    p = pr.predict_match("Real Madrid", "Barcelona", date="2025-10-26", matches=matches)
    assert pr.actual_result(matches, p) == "Real Madrid 2-1 Barcelona"
