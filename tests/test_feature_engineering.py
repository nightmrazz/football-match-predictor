"""Tests for src/feature_engineering.py and src/preprocessing.py.

The key property tested here: a match's features depend only on matches played before it.
"""

import numpy as np
import pandas as pd
import pytest

from src import feature_engineering as fe
from src import preprocessing as pp


def make_matches(rows, season="1516"):
    """rows: (date, home, away, home_goals, away_goals[, home_sot, away_sot[, home_shots, away_shots]])."""
    records = []
    for i, row in enumerate(rows):
        date, home, away, hg, ag = row[:5]
        hst, ast = row[5:7] if len(row) > 5 else (hg + 2, ag + 2)
        hs, as_ = row[7:9] if len(row) > 7 else (hst + 3, ast + 3)
        records.append({
            "match_id": i, "Date": pd.Timestamp(date), "League": "E0", "Season": season,
            "HomeTeam": home, "AwayTeam": away, "FTHG": hg, "FTAG": ag,
            "FTR": "H" if hg > ag else "D" if hg == ag else "A", "HST": hst, "AST": ast, "HS": hs, "AS": as_,
        })
    df = pd.DataFrame(records)
    cols = ["FTHG", "FTAG", "HST", "AST", "HS", "AS"]
    df[cols] = df[cols].astype("Int64")
    return df


XG_COEFS = (0.30, 0.04)  # fixed conversion for tests, so changing one result can't move the coefficients


def random_season(n_matches=60, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    rows = []
    for i in range(n_matches):
        home, away = rng.choice(teams, size=2, replace=False)
        rows.append((pd.Timestamp("2015-08-01") + pd.Timedelta(days=3 * i), home, away,
                     int(rng.poisson(1.5)), int(rng.poisson(1.1)), int(rng.integers(0, 10)), int(rng.integers(0, 10))))
    return make_matches(rows)


SIMPLE = make_matches([
    ("2015-08-08", "A", "B", 2, 0),
    ("2015-08-15", "C", "A", 1, 1),
    ("2015-08-22", "A", "D", 0, 3),
])


# --------------------------------------------------------------------------- correctness


def test_first_match_has_no_history():
    row = fe.build_features(SIMPLE).iloc[0]
    assert row["home_hist_matches"] == 0 and row["away_hist_matches"] == 0
    assert np.isnan(row["home_ppg_5"]) and np.isnan(row["home_rest_days"])


def test_rolling_values_match_hand_calculation():
    row = fe.build_features(SIMPLE).iloc[2]  # A's third match; before it: won 2-0 (home), drew 1-1 (away)
    assert row["home_ppg_5"] == pytest.approx((3 + 1) / 2)
    assert row["home_gf_5"] == pytest.approx((2 + 1) / 2)
    assert row["home_ga_5"] == pytest.approx((0 + 1) / 2)
    assert row["home_sot_for_5"] == pytest.approx((4 + 3) / 2)  # sot defaults to goals + 2
    assert row["home_hist_matches"] == 2
    assert row["home_rest_days"] == 7
    # Venue features: only A's previous HOME match (the 2-0 win) counts.
    assert row["home_venue_ppg_5"] == 3 and row["home_venue_gf_5"] == 2


def test_window_only_uses_last_five_matches():
    # A loses its first 3 matches, then wins 5; the 9th match's ppg_5 must only see the 5 wins.
    rows = [(f"2015-08-{d:02d}", "A", f"X{d}", 0, 1) for d in range(1, 4)]
    rows += [(f"2015-08-{d:02d}", "A", f"Y{d}", 2, 0) for d in range(4, 10)]
    row = fe.build_features(make_matches(rows)).iloc[8]
    assert row["home_ppg_5"] == 3.0
    assert row["home_ppg_20"] == pytest.approx((0 * 3 + 3 * 5) / 8)


def test_rest_days_are_capped():
    df = make_matches([("2015-08-08", "A", "B", 1, 0), ("2015-12-01", "A", "C", 1, 0)])
    assert fe.build_features(df).iloc[1]["home_rest_days"] == fe.MAX_REST_DAYS


# --------------------------------------------------------------------------- leakage


@pytest.mark.parametrize("changed_match", [0, 17, 42, 59])
def test_changing_a_result_never_changes_earlier_or_same_match_features(changed_match):
    original = random_season()
    altered = original.copy()
    altered.loc[changed_match, ["FTHG", "FTAG", "HST", "AST", "HS", "AS"]] = [9, 0, 15, 0, 25, 1]
    altered.loc[changed_match, "FTR"] = "H"

    # All features, including the shot and xG ones the model may not use yet.
    before = fe.build_features(original, XG_COEFS).set_index("match_id")[fe.ALL_FEATURE_COLUMNS]
    after = fe.build_features(altered, XG_COEFS).set_index("match_id")[fe.ALL_FEATURE_COLUMNS]

    upto = before.index <= changed_match
    pd.testing.assert_frame_equal(before[upto], after[upto])
    if changed_match < 50:  # sanity check: later matches of the involved teams DO change
        assert not before[~upto].equals(after[~upto])


def test_targets_are_not_features():
    assert not set(fe.ALL_FEATURE_COLUMNS) & set(fe.TARGET_COLUMNS)
    raw_result_columns = {"FTHG", "FTAG", "FTR", "HST", "AST", "HS", "AS"}
    assert not set(fe.ALL_FEATURE_COLUMNS) & raw_result_columns
    assert set(fe.FEATURE_COLUMNS) <= set(fe.ALL_FEATURE_COLUMNS)


def test_shot_xg_matches_hand_calculation():
    # A's earlier matches: 2-0 with 4 on target of 7 shots (home), 1-1 with 3 on target of 6 (away).
    row = fe.build_features(SIMPLE, XG_COEFS).iloc[2]
    a, b = XG_COEFS
    expected = ((a * 4 + b * 3) + (a * 3 + b * 3)) / 2
    assert row["home_xg_for_5"] == pytest.approx(expected)
    assert row["home_shots_for_5"] == pytest.approx((7 + 6) / 2)


def test_xg_conversion_is_fitted_on_warmup_season_only():
    warm = make_matches([("2014-08-16", "A", "B", 3, 0, 3, 0, 3, 0), ("2014-08-17", "C", "D", 0, 0, 0, 0, 10, 10)], season="1415")
    later = make_matches([("2015-08-08", "A", "C", 9, 9, 1, 1, 1, 1)], season="1516")
    later["match_id"] += 10
    both = pd.concat([warm, later], ignore_index=True)
    assert fe.fit_shot_xg(both) == pytest.approx(fe.fit_shot_xg(warm))  # the 9-9 later match is ignored
    a, b = fe.fit_shot_xg(warm)
    assert a == pytest.approx(1.0) and b == pytest.approx(0.0)  # 3 goals from 3 on target, none from 20 off target


def test_one_row_per_match_in_chronological_order():
    matches = random_season()
    out = fe.build_features(matches.sample(frac=1, random_state=1))  # shuffled input
    assert len(out) == len(matches)
    assert out["Date"].is_monotonic_increasing and out["match_id"].is_unique
    assert set(out["outcome"]) <= {"HOME_WIN", "DRAW", "AWAY_WIN"}


# --------------------------------------------------------------------------- split


def test_split_mapping():
    split = pp.assign_split(pd.Series(["1415", "1516", "2324", "2425", "2526"]))
    assert list(split) == ["warmup", "train", "train", "validation", "test"]


def test_unknown_season_raises():
    with pytest.raises(ValueError, match="not assigned"):
        pp.assign_split(pd.Series(["2728"]))


def test_seasons_are_in_exactly_one_split():
    groups = [pp.WARMUP_SEASONS, pp.TRAIN_SEASONS, pp.VALIDATION_SEASONS, pp.TEST_SEASONS, pp.LIVE_SEASONS]
    flat = [s for g in groups for s in g]
    assert len(flat) == len(set(flat))
    assert flat == sorted(flat), "splits must follow chronological order"


# --------------------------------------------------------------------------- real data (integration)


@pytest.mark.skipif(not fe.FEATURES_FILE.exists(), reason="run `python -m src.feature_engineering` first")
def test_real_feature_file():
    df = fe.load_features()
    dates = {name: (g["Date"].min(), g["Date"].max()) for name, g in df.groupby("split")}
    assert dates["warmup"][1] < dates["train"][0]
    assert dates["train"][1] < dates["validation"][0]
    assert dates["validation"][1] < dates["test"][0]
    if "live" in dates:
        assert dates["test"][1] < dates["live"][0]
    # Outside the warm-up season, only teams with no history at all may have missing values.
    later = df[df["split"] != "warmup"]
    for side in ("home", "away"):
        no_history = later[f"{side}_hist_matches"] == 0
        assert later.loc[~no_history, f"{side}_ppg_5"].notna().all()


# --------------------------------------------------------------------------- Elo ratings


def _seasons(*parts):
    """Concatenate make_matches() blocks from different seasons with unique match ids."""
    frames, offset = [], 0
    for season, rows in parts:
        df = make_matches(rows, season=season)
        df["match_id"] += offset
        offset += len(df)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _home_win_delta(home_elo, away_elo, margin=1):
    expected = 1 / (1 + 10 ** ((away_elo - home_elo - fe.ELO_HOME) / 400))
    return fe.ELO_K * fe._goal_margin_multiplier(margin) * (1 - expected)


def test_elo_is_pre_match_and_updates_after_result():
    df = make_matches([("2015-08-08", "A", "B", 1, 0), ("2015-08-15", "A", "B", 0, 0)])
    out = fe.build_features(df, XG_COEFS)
    assert out.loc[0, "home_elo"] == out.loc[0, "away_elo"] == fe.ELO_START  # own result not included
    d = _home_win_delta(fe.ELO_START, fe.ELO_START)
    assert out.loc[1, "home_elo"] == pytest.approx(fe.ELO_START + d)
    assert out.loc[1, "away_elo"] == pytest.approx(fe.ELO_START - d)


def test_elo_new_season_regresses_and_rates_promoted_teams_like_last_seasons_bottom():
    df = _seasons(
        ("1415", [("2014-08-16", "A", "B", 3, 0), ("2014-08-17", "C", "D", 1, 1)]),
        ("1516", [("2015-08-08", "A", "E", 1, 1)]),  # E is promoted
    )
    out = fe.build_features(df, XG_COEFS).set_index("match_id")
    d_ab = _home_win_delta(fe.ELO_START, fe.ELO_START, margin=3)
    expected_draw = 1 / (1 + 10 ** (-fe.ELO_HOME / 400))
    d_cd = fe.ELO_K * (0.5 - expected_draw)
    finals = sorted([fe.ELO_START + d_ab, fe.ELO_START - d_ab, fe.ELO_START + d_cd, fe.ELO_START - d_cd])
    assert out.loc[2, "home_elo"] == pytest.approx(fe.ELO_START + fe.ELO_CARRY * d_ab)
    assert out.loc[2, "away_elo"] == pytest.approx(np.mean(finals[:fe.ELO_PROMOTED_POOL]))


def test_elo_returning_team_does_not_keep_an_old_rating():
    df = _seasons(
        ("1415", [("2014-08-16", "C", "A", 5, 0), ("2014-08-17", "B", "D", 0, 0)]),
        ("1516", [("2015-08-08", "A", "B", 2, 0), ("2015-08-09", "D", "E", 1, 0)]),  # C absent
        ("1617", [("2016-08-13", "C", "A", 0, 0)]),  # C returns after a season away
    )
    out = fe.build_features(df, XG_COEFS).set_index("match_id")
    pre_c = out.loc[4, "home_elo"]
    assert pre_c < fe.ELO_START  # its strong 2014-15 rating was not carried over


def test_fixture_at_season_start_matches_training_elo():
    df = _seasons(
        ("1415", [("2014-08-16", "A", "B", 3, 0), ("2014-08-17", "C", "D", 1, 1)]),
        ("1516", [("2015-08-08", "A", "E", 1, 1), ("2015-08-15", "E", "B", 2, 1)]),
    )
    expected = fe.build_features(df, XG_COEFS).set_index("match_id")
    for i in (2, 3):
        m = df.loc[i]
        got = fe.features_for_fixture(df, m["HomeTeam"], m["AwayTeam"], m["Date"], XG_COEFS).iloc[0]
        assert got["home_elo"] == pytest.approx(expected.loc[i, "home_elo"])
        assert got["away_elo"] == pytest.approx(expected.loc[i, "away_elo"])
