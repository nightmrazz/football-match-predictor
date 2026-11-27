"""Tests for metrics, probability outputs, score matrices and model artifacts."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import evaluate as ev
from src import train_classifier as tc
from src import train_goals_model as tg
from src.feature_engineering import FEATURE_COLUMNS, FEATURES_FILE, load_features
from src.preprocessing import TRAIN_SEASONS, get_split

# --------------------------------------------------------------------------- metrics


def test_brier_score_reference_values():
    y = np.array([0, 1, 2])
    assert ev.brier_score(y, np.eye(3)) == 0.0
    assert ev.brier_score(y, np.eye(3)[[2, 0, 1]]) == 2.0
    assert ev.brier_score(y, np.full((3, 3), 1 / 3)) == pytest.approx(2 / 3)


def test_rps_rewards_near_misses():
    # True outcome HOME_WIN: predicting DRAW is penalised less than predicting AWAY_WIN.
    y = np.array([0])
    draw = ev.ranked_probability_score(y, np.array([[0, 1, 0]]))
    away = ev.ranked_probability_score(y, np.array([[0, 0, 1]]))
    assert draw == pytest.approx(0.5) and away == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [np.array([[0.5, 0.5]]), np.array([[0.6, 0.6, 0.1]]), np.array([[1.2, -0.2, 0.0]])])
def test_invalid_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        ev.check_probabilities(bad)


def test_goals_metrics_reject_non_positive_predictions():
    with pytest.raises(ValueError, match="positive"):
        ev.goals_metrics(np.array([1, 2]), np.array([1.0, 0.0]))


# --------------------------------------------------------------------------- classifier output


def test_predict_proba_has_three_normalised_columns_even_if_a_class_is_missing():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    y = np.where(X["a"] > 0, 0, 2)  # no draws in training data
    proba = tc.predict_proba(LogisticRegression().fit(X, y), X)
    assert proba.shape == (40, 3)
    assert np.allclose(proba.sum(axis=1), 1) and (proba[:, 1] == 0).all()


# --------------------------------------------------------------------------- score matrix


def test_score_matrix_is_a_valid_distribution():
    m = tg.score_matrix(1.5, 1.1)
    assert m.shape == (tg.MAX_GOALS + 1, tg.MAX_GOALS + 1)
    assert m.sum() == pytest.approx(1.0) and (m >= 0).all()
    assert tg.outcome_probabilities(m).sum() == pytest.approx(1.0)


def test_most_likely_score_is_not_rounded_expected_goals():
    # Rounding 1.6 and 1.4 would give 2-1, but the Poisson mode is floor(lambda) = 1 for both.
    home, away, p = tg.most_likely_score(tg.score_matrix(1.6, 1.4))
    assert (home, away) == (1, 1)
    assert 0 < p < 1


def test_stronger_home_team_gets_higher_home_win_probability():
    weak = tg.outcome_probabilities(tg.score_matrix(1.0, 1.5))
    strong = tg.outcome_probabilities(tg.score_matrix(2.0, 0.8))
    assert strong[0] > weak[0] and strong[2] < weak[2]


# --------------------------------------------------------------------------- artifacts


def test_artifact_round_trip(tmp_path):
    model = LogisticRegression()
    path = tmp_path / "clf.joblib"
    tc.save_artifact(path, model, "logistic_regression", {"C": 1.0}, {"log_loss": 1.0})
    artifact = tc.load_artifact(path)
    assert artifact["classes"] == ev.CLASSES and artifact["family"] == "logistic_regression"


def test_missing_artifact_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_classifier"):
        tc.load_artifact(tmp_path / "nope.joblib")


def test_artifact_with_different_features_is_rejected(tmp_path):
    path = tmp_path / "old.joblib"
    joblib.dump({"model": None, "feature_columns": ["something_else"]}, path)
    with pytest.raises(ValueError, match="different features"):
        tc.load_artifact(path)


# --------------------------------------------------------------------------- real data (integration)

needs_features = pytest.mark.skipif(not FEATURES_FILE.exists(), reason="run `python -m src.feature_engineering` first")


@needs_features
def test_training_data_comes_from_train_split_only():
    features = load_features()
    X_train, y_train = tc.get_xy(features, "train")
    train_rows = get_split(features, "train")
    assert set(train_rows["Season"]) == set(TRAIN_SEASONS)
    assert len(X_train) == len(y_train) == len(train_rows)
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert not {"outcome", "home_goals", "away_goals"} & set(X_train.columns)


@pytest.mark.skipif(not (tc.CLASSIFIER_FILE.exists() and tg.GOALS_FILE.exists()), reason="train the models first")
def test_saved_models_produce_valid_predictions():
    val = load_features().query("split == 'validation'")
    clf = tc.load_artifact()
    proba = tc.predict_proba(clf["model"], val[FEATURE_COLUMNS])
    ev.check_probabilities(proba)

    goals = tg.load_goals_artifact()
    lam_h, lam_a = tg.predict_expected_goals(goals["models"], val[FEATURE_COLUMNS])
    assert (lam_h > 0).all() and (lam_a > 0).all()
    assert 1.0 < lam_h.mean() < 2.0 and 0.8 < lam_a.mean() < 1.6  # plausible league averages
