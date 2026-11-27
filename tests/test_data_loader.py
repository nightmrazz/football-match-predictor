"""Tests for src/data_loader.py.

Unit tests use tiny hand-written CSV snippets that reproduce quirks of the real
football-data.co.uk files. They are test inputs only, never used for modelling.
"""

import pandas as pd
import pytest

from src import data_loader as dl

# Old-style file: two-digit years, no Time column, trailing empty row.
OLD_FORMAT_CSV = (
    "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,B365H\n"
    "E0,16/08/14,Arsenal,Crystal Palace,2,1,H,14,4,6,2,1.25\n"
    "E0,17/08/14,Liverpool,Southampton,2,1,H,12,7,5,3,1.40\n"
    ",,,,,,,,,,,\n"
)

# New-style file: UTF-8 byte-order mark, four-digit years, Time column.
NEW_FORMAT_CSV = (
    "﻿Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST\n"
    "E0,16/08/2024,20:00,Man United,Fulham,1,0,H,14,10,5,2\n"
    "E0,17/08/2024,12:30,Ipswich,Liverpool,0,2,A,7,18,2,5\n"
)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def make_matches(rows):
    """Build a minimal processed-style frame from (season, date, home, away, hg, ag, ftr) tuples."""
    df = pd.DataFrame(rows, columns=["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    df.insert(0, "League", "E0")
    df.insert(1, "Div", "E0")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Time"] = pd.NA
    df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype("Int64")
    return df


VALID_ROWS = [
    ("2425", "2024-08-16", "A", "B", 2, 1, "H"),
    ("2425", "2024-08-17", "C", "D", 0, 0, "D"),
    ("2425", "2024-08-18", "B", "C", 0, 3, "A"),
]


# --------------------------------------------------------------------------- dates


def test_parse_dates_handles_two_and_four_digit_years():
    parsed = dl.parse_match_dates(pd.Series(["16/08/14", "05/08/2018", "24/05/2026"]))
    assert list(parsed) == [pd.Timestamp(2014, 8, 16), pd.Timestamp(2018, 8, 5), pd.Timestamp(2026, 5, 24)]


def test_parse_dates_is_day_first():
    # 05/08 must be 5 August, not 8 May.
    assert dl.parse_match_dates(pd.Series(["05/08/2018"])).iloc[0].month == 8


def test_parse_dates_marks_garbage_as_missing():
    assert dl.parse_match_dates(pd.Series(["not a date"])).isna().all()


# --------------------------------------------------------------------------- loading


def test_load_old_format(tmp_path):
    df = dl.load_raw_season(write(tmp_path, "1415.csv", OLD_FORMAT_CSV), "E0", "1415")
    assert len(df) == 2, "trailing empty row should be dropped"
    assert df["Time"].isna().all(), "missing Time column should be added as empty"
    assert df.loc[0, "Date"] == pd.Timestamp(2014, 8, 16)
    assert (df["League"] == "E0").all() and (df["Season"] == "1415").all()
    assert "B365H" not in df.columns, "betting odds are deliberately excluded"


def test_load_new_format_strips_bom(tmp_path):
    df = dl.load_raw_season(write(tmp_path, "2425.csv", NEW_FORMAT_CSV), "E0", "2425")
    assert "Div" in df.columns  # would be "﻿Div" if the BOM were not stripped
    assert df.loc[1, "AwayTeam"] == "Liverpool"
    assert df["FTHG"].dtype == "Int64"


def test_load_rejects_file_without_required_columns(tmp_path):
    path = write(tmp_path, "bad.csv", "Div,Date,HomeTeam\nE0,16/08/2024,Arsenal\n")
    with pytest.raises(dl.DataValidationError, match="missing required columns"):
        dl.load_raw_season(path, "E0", "2425")


def test_build_raises_helpful_error_when_raw_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        dl.build_match_dataset(raw_dir=tmp_path)


# --------------------------------------------------------------------------- validation


def test_valid_data_passes():
    df = make_matches(VALID_ROWS)
    assert dl.validate_matches(df, expected_per_season=None) is df


@pytest.mark.parametrize(
    "bad_row, message",
    [
        (("2425", "2024-08-19", "A", "D", 1, 0, "A"), "FTR disagrees with the score"),
        (("2425", "2024-08-19", "A", "D", -1, 0, "A"), "Negative goal counts"),
        (("2425", "2024-08-19", "A", "A", 1, 0, "H"), "playing itself"),
        (("2425", "2024-08-19", "A", "D", 1, 0, "X"), "Unknown FTR"),
        (("2425", "2023-01-01", "A", "D", 1, 0, "H"), "dates outside"),
        (("2425", "2024-08-19", "A", "B", 1, 0, "H"), "repeated home/away pairings"),
        (("2425", "2024-08-19", None, "D", 1, 0, "H"), "missing values in required column HomeTeam"),
    ],
)
def test_validation_catches_bad_rows(bad_row, message):
    df = make_matches(VALID_ROWS + [bad_row])
    with pytest.raises(dl.DataValidationError, match=message):
        dl.validate_matches(df, expected_per_season=None)


def test_validation_checks_season_size():
    with pytest.raises(dl.DataValidationError, match="expected 380"):
        dl.validate_matches(make_matches(VALID_ROWS))


def test_season_window_covers_covid_delayed_finish():
    start, end = dl.season_date_window("1920")
    assert start <= pd.Timestamp(2019, 8, 9) and pd.Timestamp(2020, 7, 26) <= end


# --------------------------------------------------------------------------- ordering


def test_sort_chronologically_orders_by_date_then_time():
    df = make_matches(VALID_ROWS)[::-1].reset_index(drop=True)  # reversed input
    df["Time"] = ["15:00", "15:00", "12:30"]
    out = dl.sort_chronologically(df)
    assert out["Date"].is_monotonic_increasing
    assert list(out["HomeTeam"]) == ["A", "C", "B"]


# --------------------------------------------------------------------------- real data (integration)


@pytest.mark.skipif(not dl.PROCESSED_FILE.exists(), reason="run `python -m src.data_loader prepare` first")
def test_processed_dataset_is_clean_and_ordered():
    df = dl.load_processed()
    assert df["Date"].is_monotonic_increasing
    assert df["match_id"].tolist() == list(range(len(df)))
    complete = df[df["Season"] != dl.CURRENT_SEASON]
    assert len(complete) == len(dl.LEAGUES) * len(dl.SEASONS) * dl.MATCHES_PER_SEASON
    dl.validate_matches(df)
    # Every team plays 19 home and 19 away matches per complete season.
    home_counts = complete.groupby(["League", "Season", "HomeTeam"]).size()
    away_counts = complete.groupby(["League", "Season", "AwayTeam"]).size()
    assert (home_counts == 19).all() and (away_counts == 19).all()
    # The current season comes after all complete seasons.
    current = df[df["Season"] == dl.CURRENT_SEASON]
    assert current.empty or current["Date"].min() > complete["Date"].max()


def test_current_season_may_be_incomplete_but_not_overfull():
    rows = [("2627", f"2026-08-{d:02d}", f"H{d}", f"A{d}", 1, 0, "H") for d in range(10, 20)]
    df = pd.DataFrame(rows, columns=["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    df.insert(0, "League", "E0"); df.insert(1, "Div", "E0")
    df["Date"] = pd.to_datetime(df["Date"]); df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype("Int64")
    dl.validate_matches(df)  # 10 of 380 matches: fine for the season in progress
    with pytest.raises(dl.DataValidationError, match="expected 9"):
        dl.validate_matches(df, expected_per_season=9)
