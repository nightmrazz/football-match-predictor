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


def test_every_feature_belongs_to_one_factor_group():
    from src.export_web import factor_groups
    groups = factor_groups(PER_TEAM_FEATURES)
    listed = [f for g in groups for f in g["features"]]
    assert sorted(listed) == sorted(PER_TEAM_FEATURES)
    with pytest.raises(ValueError, match="mystery"):
        factor_groups(PER_TEAM_FEATURES + ["mystery_stat"])


def test_factor_effects_of_a_model_that_ignores_features_are_zero():
    from src.export_web import factor_groups, web_explain
    n = 2 * len(PER_TEAM_FEATURES)
    side = lambda b: {"median": [0.0] * n, "mean": [0.5] * n, "scale": [1.0] * n, "coef": [0.0] * n, "intercept": b}
    export = {"max_goals": 10, "features": PER_TEAM_FEATURES, "factors": factor_groups(PER_TEAM_FEATURES),
              "model": {"home": side(np.log(1.5)), "away": side(np.log(1.1))},
              "teams": {"A": {"home": [3.0] * len(PER_TEAM_FEATURES)}, "B": {"away": [None] * len(PER_TEAM_FEATURES)}}}
    effects = web_explain(export, "A", "B")
    p = tg.outcome_probabilities(tg.score_matrix(1.5, 1.1))
    assert effects.pop("home_advantage") == pytest.approx(p[0] - p[2])
    assert all(abs(v) < 1e-12 for v in effects.values())


def test_head_to_head_is_newest_first_limited_and_keyed_by_sorted_pair():
    import pandas as pd
    from src.export_web import head_to_head
    m = pd.DataFrame({"League": "E0", "Date": pd.to_datetime([f"20{y}-01-01" for y in range(15, 22)]),
                      "HomeTeam": ["B", "A"] * 3 + ["C"], "AwayTeam": ["A", "B"] * 3 + ["A"],
                      "FTHG": range(7), "FTAG": 0})
    out = head_to_head(m, "E0", ["A", "B"], limit=3)
    assert list(out) == ["A|B"]  # C is not a current team
    assert [g[0] for g in out["A|B"]] == ["2020-01-01", "2019-01-01", "2018-01-01"]


def test_schedule_export_keeps_upcoming_fixtures_and_results_after_the_data():
    import pandas as pd
    from src.export_web import schedule_export
    ts = lambda s: pd.Timestamp(s, tz="UTC")
    lm = pd.DataFrame([
        {"League": "E0", "start": ts("2026-12-03 20:00"), "status": "final", "home": "A", "away": "B", "hg": 1, "ag": 1},  # in data
        {"League": "E0", "start": ts("2026-12-05 15:00"), "status": "final", "home": "C", "away": "D", "hg": 0, "ag": 2},
        {"League": "E0", "start": ts("2026-12-06 14:00"), "status": "scheduled", "home": "E", "away": "F", "hg": None, "ag": None},
        {"League": "E0", "start": ts("2026-12-30 14:00"), "status": "scheduled", "home": "G", "away": "H", "hg": None, "ag": None},
    ])
    out = schedule_export(lm, pd.Timestamp("2026-12-03"), ts("2026-12-05 23:00"))
    assert out["live_results"]["E0"] == [["2026-12-05", "C", "D", 0, 2]]
    assert out["fixtures"]["E0"] == [["2026-12-06T14:00:00Z", "E", "F"]]  # the Dec 30 match is more than a week ahead
