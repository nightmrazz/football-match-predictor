"""Tests for the prediction journal in src/journal.py (synthetic data, no download needed)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import journal as jr


def fake_prediction(home="A", away="B", probs=(0.5, 0.3, 0.2)):
    return SimpleNamespace(home=home, away=away, probabilities=np.array(probs), expected_goals=(1.5, 1.0))


def matches(*rows):
    return pd.DataFrame([{"HomeTeam": h, "AwayTeam": a, "Date": pd.Timestamp(d), "FTHG": hg, "FTAG": ag,
                          "FTR": "H" if hg > ag else "D" if hg == ag else "A"} for h, a, d, hg, ag in rows])


def test_log_appends_rows_with_header_once(tmp_path):
    path = tmp_path / "j.csv"
    jr.log_prediction(fake_prediction(), pd.Timestamp("2026-11-23"), "E0", path=path)
    jr.log_prediction(fake_prediction("C", "D"), pd.Timestamp("2026-11-23"), "E0", path=path)
    j = jr.load_journal(path)
    assert list(j.columns) == jr.COLUMNS and len(j) == 2
    assert j.loc[0, "p_home"] == 0.5 and j.loc[1, "home"] == "C"


def test_only_matches_played_after_the_data_are_counted(tmp_path):
    path = tmp_path / "j.csv"
    jr.log_prediction(fake_prediction(), pd.Timestamp("2026-11-23"), "E0", path=path)
    # The earlier A-B meeting (inside the data) must not be used; the later one is the predicted match.
    m = matches(("A", "B", "2026-09-01", 0, 3), ("A", "B", "2026-11-29", 2, 1))
    scored = jr.attach_results(jr.load_journal(path), m)
    assert scored.loc[0, "Date"] == pd.Timestamp("2026-11-29") and scored.loc[0, "FTR"] == "H"


def test_unplayed_fixture_stays_pending(tmp_path):
    path = tmp_path / "j.csv"
    jr.log_prediction(fake_prediction(), pd.Timestamp("2026-11-23"), "E0", path=path)
    scored = jr.attach_results(jr.load_journal(path), matches(("A", "B", "2026-09-01", 1, 1)))
    assert scored["FTR"].isna().all()
    assert jr.score(scored).empty


def test_repeated_prediction_of_a_fixture_counts_once(tmp_path):
    path = tmp_path / "j.csv"
    jr.log_prediction(fake_prediction(probs=(0.4, 0.3, 0.3)), pd.Timestamp("2026-11-20"), "E0", path=path)
    jr.log_prediction(fake_prediction(probs=(0.6, 0.2, 0.2)), pd.Timestamp("2026-11-23"), "E0", path=path)
    scored = jr.attach_results(jr.load_journal(path), matches(("A", "B", "2026-11-29", 1, 0)))
    assert len(scored) == 1 and scored.loc[0, "p_home"] == 0.6  # made with the most recent data


def test_per_match_metrics():
    scored = pd.DataFrame({"p_home": [0.5, 0.2], "p_draw": [0.3, 0.3], "p_away": [0.2, 0.5], "FTR": ["H", "H"]})
    done = jr.score(scored)
    assert done["hit"].tolist() == [True, False]
    np.testing.assert_allclose(done["log_loss"], -np.log([0.5, 0.2]))
    # RPS for a home win with (0.5, 0.3, 0.2): ((0.5-1)^2 + (0.8-1)^2) / 2
    assert done["rps"].iloc[0] == pytest.approx((0.25 + 0.04) / 2)


def test_site_export_is_imported_once(tmp_path):
    path, export = tmp_path / "j.csv", tmp_path / "site_journal.csv"
    jr.log_prediction(fake_prediction(), pd.Timestamp("2026-11-23"), "E0", path=path)
    row = {"logged_at": "2026-12-03T10:00:00", "data_through": "2026-11-30", "league": "SP1", "home": "Barcelona",
           "away": "Ath Madrid", "p_home": 0.69, "p_draw": 0.17, "p_away": 0.14, "xg_home": 2.44, "xg_away": 0.99,
           "source": "anything"}
    pd.DataFrame([row]).to_csv(export, index=False)
    assert jr.import_site_journal(export, path) == (1, 0)
    assert jr.import_site_journal(export, path) == (0, 1)  # importing the same file again adds nothing
    j = jr.load_journal(path)
    assert len(j) == 2 and j.iloc[-1]["source"] == "site"


def test_import_refuses_other_files(tmp_path):
    bad = tmp_path / "x.csv"
    pd.DataFrame([{"a": 1}]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="not a journal export"):
        jr.import_site_journal(bad, tmp_path / "j.csv")


def test_auto_saved_site_predictions_are_read_once(tmp_path):
    path, site = tmp_path / "j.csv", tmp_path / "site_predictions.csv"
    jr.log_prediction(fake_prediction(), pd.Timestamp("2026-11-23"), "E0", path=path)
    row = {"logged_at": "2026-12-03T10:00:00", "data_through": "2026-11-30", "league": "SP1", "home": "Barcelona",
           "away": "Ath Madrid", "p_home": 0.69, "p_draw": 0.17, "p_away": 0.14, "xg_home": 2.44, "xg_away": 0.99,
           "source": "site"}
    pd.DataFrame([row, row]).to_csv(site, index=False)  # the same prediction twice
    j = jr.load_journal(path, site_path=site)
    assert len(j) == 2 and set(j["source"]) == {"cli", "site"}
    assert len(jr.load_journal(path)) == 1  # a custom journal path does not pick up the default site file


def test_exact_score_counts_when_tied_with_the_most_likely():
    # xG 1.38 vs 1.00: 1:0 and 1:1 are equally likely (away P(0) = P(1) when lambda = 1)
    assert jr.score_guessed(1.38, 1.00, 1, 1) and jr.score_guessed(1.38, 1.00, 1, 0)
    assert not jr.score_guessed(1.38, 1.00, 2, 2)


def test_provisional_results_are_flagged_and_used_until_football_data_has_them():
    m = matches(("A", "B", "2026-11-29", 1, 0)).assign(provisional=False)
    prov = matches(("C", "D", "2026-12-05", 2, 2)).assign(provisional=True)
    j = pd.DataFrame([{**{c: None for c in jr.COLUMNS}, "logged_at": "x", "data_through": pd.Timestamp("2026-11-23"),
                       "league": "E0", "home": "C", "away": "D", "p_home": .5, "p_draw": .3, "p_away": .2,
                       "xg_home": 1.5, "xg_away": 1.0}])
    scored = jr.attach_results(j, pd.concat([m, prov], ignore_index=True))
    assert scored.loc[0, "FTR"] == "D" and bool(scored.loc[0, "provisional"]) is True
