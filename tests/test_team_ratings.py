"""Tests for the time-decayed team ratings in src/team_ratings.py (synthetic league, no download)."""

import numpy as np
import pandas as pd
import pytest

from src import team_ratings as tr

TEAMS = ["Strong", "Mid1", "Mid2", "Weak"]


def make_league(weeks=60, seed=0):
    """Round robins on Saturdays; Strong scores more, Weak concedes more."""
    rng = np.random.default_rng(seed)
    att = {"Strong": 0.5, "Mid1": 0.0, "Mid2": 0.0, "Weak": -0.3}
    rows, mid = [], 0
    for w in range(weeks):
        date = pd.Timestamp("2020-01-04") + pd.Timedelta(weeks=w)
        for h, a in [("Strong", "Weak"), ("Mid1", "Mid2"), ("Weak", "Mid1"), ("Mid2", "Strong")][: 2 + w % 3]:
            lam_h = np.exp(0.3 + att[h] - (0.3 if a == "Weak" else 0)) * 1.0
            lam_a = np.exp(0.1 + att[a] - (0.3 if h == "Weak" else 0))
            rows.append({"match_id": mid, "League": "E0", "Date": date, "HomeTeam": h, "AwayTeam": a,
                         "FTHG": rng.poisson(lam_h), "FTAG": rng.poisson(lam_a)})
            mid += 1
    return pd.DataFrame(rows)


def ratings_of(matches, match_id):
    r = tr.compute_ratings(matches)
    return r[r["match_id"] == match_id].sort_values("is_home").reset_index(drop=True)


def test_ratings_recover_strong_and_weak_teams():
    m = make_league()
    r = tr.compute_ratings(m).merge(m[["match_id", "HomeTeam"]], on="match_id")
    last = r[r["match_id"] == r["match_id"].max()]
    final = tr.fit_ratings(m, m["Date"].max() + pd.Timedelta(days=1))
    assert final["Strong"][0] > final["Mid1"][0] > final["Weak"][0]
    assert final["Weak"][1] < final["Mid1"][1]
    assert last[["dc_attack", "dc_defence"]].notna().all().all()


def test_a_result_never_changes_ratings_of_its_own_week_or_earlier():
    m = make_league(weeks=90)
    target = m[m["Date"] == m["Date"].unique()[70]]  # late enough for ratings to exist
    assert ratings_of(m, target["match_id"].min())["dc_attack"].notna().all()
    changed = m.copy()
    changed.loc[target.index, ["FTHG", "FTAG"]] = [9, 0]  # absurd results in week 70
    for mid in list(target["match_id"]) + [target["match_id"].min() - 1]:
        pd.testing.assert_frame_equal(ratings_of(m, mid), ratings_of(changed, mid))
    later = m.loc[m["Date"] > target["Date"].iloc[0], "match_id"].min()
    assert not ratings_of(m, later).equals(ratings_of(changed, later))


def test_no_ratings_before_enough_history():
    m = make_league(weeks=10)
    assert tr.compute_ratings(m)["dc_attack"].isna().all()


def test_future_fixture_gets_ratings_but_is_not_fitted():
    m = make_league()
    fixture = pd.DataFrame([{"match_id": 10_000, "League": "E0", "Date": m["Date"].max() + pd.Timedelta(days=7),
                             "HomeTeam": "Strong", "AwayTeam": "Weak", "FTHG": np.nan, "FTAG": np.nan}])
    r = ratings_of(pd.concat([m, fixture], ignore_index=True), 10_000)
    assert r[["dc_attack", "dc_defence"]].notna().all().all()
    assert r.loc[r["is_home"], "dc_attack"].iloc[0] == pytest.approx(
        tr.fit_ratings(m, fixture["Date"].iloc[0] - pd.Timedelta(days=fixture["Date"].iloc[0].weekday()))["Strong"][0])
