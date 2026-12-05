"""Tests for the European-fixture flags and the API Ninjas helpers (no network or key needed)."""

import pandas as pd

from src import api_ninjas as an
from src.experiment_europe import europe_flags

DAY = 86400


def test_europe_flags_use_a_four_day_window_on_both_sides():
    fixtures = pd.DataFrame({"fixture": [1], "kickoff": [10 * DAY], "home_id": [7], "away_id": [8]})
    european = pd.DataFrame({"team_id": [7, 7, 8], "kickoff": [7 * DAY, 13 * DAY, 5 * DAY]})
    f = europe_flags(fixtures, european).iloc[0]
    assert f["home_europe_before"] == 1 and f["home_europe_after"] == 1  # 3 days before and after
    assert f["away_europe_before"] == 0 and f["away_europe_after"] == 0  # 5 days before: outside


def test_team_names_match_exactly_or_by_alias_never_by_resemblance():
    names = ["Real Madrid", "Atlético Madrid", "Manchester City", "Celta Vigo", "Arsenal"]
    assert an.match_team("Ath Madrid", names) == "Atlético Madrid"
    assert an.match_team("Man City", names) == "Manchester City"
    assert an.match_team("Celta", names) == "Celta Vigo"
    assert an.match_team("Arsenal", names) == "Arsenal"
    assert an.match_team("Getafe", names) is None  # not in Europe, even though names look alike


def test_schedule_note_shows_last_and_next_match():
    m = pd.DataFrame({"competition": ["ucl", "ucl"], "team": ["Arsenal", "Arsenal"],
                      "start": pd.to_datetime(["2026-11-24 20:00", "2026-12-09 20:00"], utc=True)})
    note = an.schedule_note("Arsenal", pd.Timestamp("2026-12-02", tz="UTC"), m)
    assert note == "last Champions League 24.11 20:00 UTC, next Champions League 09.12 20:00 UTC"
    assert an.schedule_note("Getafe", pd.Timestamp("2026-12-02", tz="UTC"), m) is None


def test_aliases_cover_promoted_and_renamed_clubs():
    names = ["Hull City", "Coventry City", "Racing Santander", "Deportivo", "Deportivo Alavés"]
    assert an.match_team("Hull", names) == "Hull City"
    assert an.match_team("Coventry", names) == "Coventry City"
    assert an.match_team("Santander", names) == "Racing Santander"
    assert an.match_team("La Coruna", names) == "Deportivo"
