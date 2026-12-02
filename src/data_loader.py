"""Download, load, validate and combine historical match data from football-data.co.uk.

Pipeline:
    1. download  -> data/raw/<league>/<season>.csv   (exact bytes from the website, never edited)
    2. prepare   -> data/processed/matches.csv       (cleaned, validated, chronologically sorted)

The current, unfinished season changes every week, so it is always re-downloaded by `update`.

Usage:
    python -m src.data_loader download
    python -m src.data_loader prepare
    python -m src.data_loader update     # refresh the current season, then prepare + rebuild features
"""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / "matches.csv"

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A"}
# Season codes like "1415" = 2014-15.
SEASONS = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2014, 2026)]  # complete seasons
# Season in progress: used only as recent history for predictions, never for training or evaluation.
# When it finishes, move it to SEASONS and set the next one here.
CURRENT_SEASON = "2627"
ALL_SEASONS = SEASONS + [CURRENT_SEASON]
MATCHES_PER_SEASON = 380  # 20 teams, double round robin, in both leagues

# Columns known before kickoff + the targets. Everything else in the raw file is ignored for now.
ID_COLUMNS = ["Div", "Date", "Time", "HomeTeam", "AwayTeam"]
TARGET_COLUMNS = ["FTHG", "FTAG", "FTR"]
# Post-match statistics. NEVER usable as features for the same match; only as lagged
# (previous-match) features later on.
POST_MATCH_STAT_COLUMNS = ["HS", "AS", "HST", "AST"]
REQUIRED_COLUMNS = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

VALID_RESULTS = {"H", "D", "A"}


class DataValidationError(ValueError):
    """Raised when match data fails a validation check."""


# --------------------------------------------------------------------------- download


def season_url(league: str, season: str) -> str:
    return BASE_URL.format(league=league, season=season)


def raw_path(league: str, season: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / league / f"{season}.csv"


def download_season(league: str, season: str, raw_dir: Path = RAW_DIR, overwrite: bool = False) -> Path:
    """Download one league-season CSV and store the bytes unchanged."""
    path = raw_path(league, season, raw_dir)
    if path.exists() and not overwrite:
        return path
    with urllib.request.urlopen(season_url(league, season), timeout=60) as response:
        content = response.read()
    if not content.strip():
        raise DataValidationError(f"Empty file downloaded for {league} {season}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def download_all(raw_dir: Path = RAW_DIR, overwrite: bool = False) -> pd.DataFrame:
    """Download every configured league-season and write a manifest with checksums.

    Complete seasons are skipped if already present (unless overwrite); the current season is
    always re-downloaded because new matches are added to it every week.
    """
    records = []
    for league in LEAGUES:
        for season in ALL_SEASONS:
            path = download_season(league, season, raw_dir, overwrite or season == CURRENT_SEASON)
            records.append(
                {
                    "league": league,
                    "season": season,
                    "url": season_url(league, season),
                    "file": path.relative_to(raw_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            )
            print(f"  {league} {season}: {path.stat().st_size:,} bytes")
    manifest = pd.DataFrame(records)
    manifest.to_csv(raw_dir / "manifest.csv", index=False)
    return manifest


# --------------------------------------------------------------------------- loading


def parse_match_dates(dates: pd.Series) -> pd.Series:
    """Parse football-data dates, which are dd/mm/yy in older files and dd/mm/yyyy in newer ones.

    Formats are chosen explicitly by string length instead of letting pandas guess,
    because guessing can silently swap day and month (e.g. 05/08 -> May 8th).
    """
    text = dates.astype(str).str.strip()
    short = text.str.len() == 8  # dd/mm/yy
    parsed = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    parsed[short] = pd.to_datetime(text[short], format="%d/%m/%y", errors="coerce")
    parsed[~short] = pd.to_datetime(text[~short], format="%d/%m/%Y", errors="coerce")
    return parsed


def _decode(raw_bytes: bytes) -> str:
    # utf-8-sig strips the byte-order mark present in recent files; a few old files are latin-1.
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def load_raw_season(path: Path, league: str, season: str) -> pd.DataFrame:
    """Read one raw CSV and keep only the columns this project uses."""
    df = pd.read_csv(io.StringIO(_decode(Path(path).read_bytes())))
    df.columns = df.columns.str.strip()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"{path}: missing required columns {missing}")

    # Raw files sometimes end with empty ",,,," rows.
    df = df.dropna(subset=["HomeTeam", "AwayTeam"], how="all")

    keep = ID_COLUMNS + TARGET_COLUMNS + POST_MATCH_STAT_COLUMNS
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA  # e.g. "Time" only exists from 2019-20 onwards
    df = df[keep].copy()

    df["Date"] = parse_match_dates(df["Date"])
    for col in ["HomeTeam", "AwayTeam", "FTR", "Div"]:
        df[col] = df[col].astype("string").str.strip()
    for col in ["FTHG", "FTAG"] + POST_MATCH_STAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    df.insert(0, "League", league)
    df.insert(1, "Season", season)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- validation


def season_date_window(season: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Plausible date range for a season code. Wide enough for the COVID-delayed 2019-20 finish."""
    start_year = 2000 + int(season[:2])
    return pd.Timestamp(start_year, 7, 1), pd.Timestamp(start_year + 1, 8, 31)


def validate_matches(df: pd.DataFrame, expected_per_season: int | None = MATCHES_PER_SEASON) -> pd.DataFrame:
    """Check the dataset for problems. Collects every problem and raises them together."""
    problems: list[str] = []

    missing = [c for c in ["League", "Season"] + REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")

    core = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    null_counts = df[core].isna().sum()
    for col, n in null_counts[null_counts > 0].items():
        problems.append(f"{n} missing values in required column {col}")

    if (df["HomeTeam"] == df["AwayTeam"]).any():
        problems.append("A team is listed as playing itself")

    if ((df["FTHG"] < 0) | (df["FTAG"] < 0)).any():
        problems.append("Negative goal counts")

    bad_result = ~df["FTR"].isin(VALID_RESULTS) & df["FTR"].notna()
    if bad_result.any():
        problems.append(f"Unknown FTR values: {sorted(df.loc[bad_result, 'FTR'].unique())}")

    # The result label must agree with the score.
    implied = pd.Series(pd.NA, index=df.index, dtype="string")
    implied[df["FTHG"] > df["FTAG"]] = "H"
    implied[df["FTHG"] == df["FTAG"]] = "D"
    implied[df["FTHG"] < df["FTAG"]] = "A"
    mismatch = (implied != df["FTR"]).fillna(False)
    if mismatch.any():
        problems.append(f"{int(mismatch.sum())} rows where FTR disagrees with the score")

    dupes = df.duplicated(subset=["League", "Date", "HomeTeam", "AwayTeam"])
    if dupes.any():
        problems.append(f"{int(dupes.sum())} duplicate matches")

    # The same home/away pairing should occur only once per league-season.
    pair_dupes = df.duplicated(subset=["League", "Season", "HomeTeam", "AwayTeam"])
    if pair_dupes.any():
        problems.append(f"{int(pair_dupes.sum())} repeated home/away pairings within a season")

    for season, group in df.groupby("Season"):
        start, end = season_date_window(season)
        outside = ~group["Date"].between(start, end) & group["Date"].notna()
        if outside.any():
            problems.append(f"Season {season}: {int(outside.sum())} dates outside {start.date()}..{end.date()}")

    if expected_per_season is not None:
        counts = df.groupby(["League", "Season"]).size()
        for (league, season), n in counts.items():
            # A season in progress may have fewer matches, never more.
            if (n > expected_per_season) if season == CURRENT_SEASON else (n != expected_per_season):
                problems.append(f"{league} {season}: {n} matches, expected {expected_per_season}")

    if problems:
        raise DataValidationError("Data validation failed:\n  - " + "\n  - ".join(problems))
    return df


# --------------------------------------------------------------------------- combine


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by kickoff date (then time). Ties are broken deterministically by league and team."""
    return df.sort_values(
        ["Date", "Time", "League", "HomeTeam"], na_position="last", kind="mergesort"
    ).reset_index(drop=True)


def build_match_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load every raw season, validate, sort chronologically and add a stable match_id."""
    frames = []
    for league in LEAGUES:
        for season in ALL_SEASONS:
            path = raw_path(league, season, raw_dir)
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found. Run `python -m src.data_loader download` first "
                    f"or download {season_url(league, season)} manually into that path."
                )
            frames.append(load_raw_season(path, league, season))
    df = sort_chronologically(pd.concat(frames, ignore_index=True))
    validate_matches(df)
    df.insert(0, "match_id", range(len(df)))
    return df


def load_processed(path: Path = PROCESSED_FILE) -> pd.DataFrame:
    """Load the processed dataset with correct dtypes."""
    df = pd.read_csv(path, parse_dates=["Date"], dtype={"Season": str, "Time": str})
    for col in ["FTHG", "FTAG"] + POST_MATCH_STAT_COLUMNS:
        df[col] = df[col].astype("Int64")
    return df


def summarize(df: pd.DataFrame) -> str:
    lines = [
        f"Matches: {len(df):,}",
        f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}",
        f"Leagues: {', '.join(f'{k} ({LEAGUES[k]})' for k in sorted(df['League'].unique()))}",
        f"Seasons: {df['Season'].nunique()} ({df['Season'].min()}..{df['Season'].max()})",
        f"Distinct teams: {pd.concat([df['HomeTeam'], df['AwayTeam']]).nunique()}",
        "Result share: "
        + ", ".join(f"{k}={v:.1%}" for k, v in df["FTR"].value_counts(normalize=True).items()),
        "Missing values per column:",
    ]
    lines += [f"  {col}: {n}" for col, n in df.isna().sum().items() if n > 0]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "prepare", "update"])
    parser.add_argument("--overwrite", action="store_true", help="Re-download complete seasons that already exist")
    args = parser.parse_args()

    if args.command in ("download", "update"):
        print(f"Downloading {len(LEAGUES)} leagues x {len(ALL_SEASONS)} seasons into {RAW_DIR} "
              f"(current season {CURRENT_SEASON} is always refreshed)")
        download_all(overwrite=args.overwrite)
    if args.command in ("prepare", "update"):
        df = build_match_dataset()
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_FILE, index=False)
        print(f"Validation passed. Wrote {PROCESSED_FILE}\n")
        print(summarize(df))
        current = df[df["Season"] == CURRENT_SEASON]
        for league, n in current.groupby("League").size().items():
            print(f"Current season {CURRENT_SEASON} {league}: {n} matches, latest {current.loc[current['League'] == league, 'Date'].max().date()}")
    if args.command == "update":
        from src.feature_engineering import main as build_features_main  # imported here to avoid a circular import
        print()
        build_features_main()


if __name__ == "__main__":
    main()
