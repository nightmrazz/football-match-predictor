"""Build pre-match features from the processed match table.

Every feature for a match uses ONLY matches that were played strictly before it.
This is guaranteed by `shift(1)` before every rolling window: a team's statistics are
computed over its history and then shifted one match forward, so the current match's
result is never part of its own features.

Fallback for teams with little history (e.g. newly promoted teams):
  * fewer previous matches than the window -> average over the matches that exist
  * no previous matches at all              -> feature is left missing (NaN), and
    `hist_matches` = 0 tells the model so. Missing values are imputed later by a
    preprocessing step fitted on the training split only.

Shot-based xG (an approximation; real xG needs the location and type of every shot):
    xG = a * shots_on_target + b * shots_off_target
`a` and `b` are fitted on the warm-up season (2014-15) only, which precedes every
train/validation/test match, so the conversion itself carries no information from them.

Usage:
    python -m src.feature_engineering
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data_loader import PROCESSED_DIR, load_processed
from src.preprocessing import WARMUP_SEASONS, assign_split

FEATURES_FILE = PROCESSED_DIR / "features.csv"

SHORT_WINDOW = 5
LONG_WINDOW = 20
MAX_REST_DAYS = 30  # longer gaps (summer / winter breaks) are capped
MAX_HISTORY = 38    # one full season; more history than this adds no information to the count

OUTCOME_LABELS = {"H": "HOME_WIN", "D": "DRAW", "A": "AWAY_WIN"}

# Per-team statistics, computed over all of a team's matches (home and away).
TEAM_STATS = {
    f"ppg_{SHORT_WINDOW}": ("points", SHORT_WINDOW),
    f"gf_{SHORT_WINDOW}": ("gf", SHORT_WINDOW),
    f"ga_{SHORT_WINDOW}": ("ga", SHORT_WINDOW),
    f"sot_for_{SHORT_WINDOW}": ("sot_for", SHORT_WINDOW),
    f"sot_against_{SHORT_WINDOW}": ("sot_against", SHORT_WINDOW),
    f"ppg_{LONG_WINDOW}": ("points", LONG_WINDOW),
    f"gf_{LONG_WINDOW}": ("gf", LONG_WINDOW),
    f"ga_{LONG_WINDOW}": ("ga", LONG_WINDOW),
}
# Venue-specific statistics: home team's previous HOME matches, away team's previous AWAY matches.
VENUE_STATS = {
    f"venue_ppg_{SHORT_WINDOW}": ("points", SHORT_WINDOW),
    f"venue_gf_{SHORT_WINDOW}": ("gf", SHORT_WINDOW),
    f"venue_ga_{SHORT_WINDOW}": ("ga", SHORT_WINDOW),
}
OTHER_STATS = ["rest_days", "hist_matches"]
# Shot volume and shot-based xG; computed for every match, used by the model only if FEATURE_SET says so.
SHOT_STATS = {
    f"shots_for_{SHORT_WINDOW}": ("shots_for", SHORT_WINDOW),
    f"shots_against_{SHORT_WINDOW}": ("shots_against", SHORT_WINDOW),
    f"xg_for_{SHORT_WINDOW}": ("xg_for", SHORT_WINDOW),
    f"xg_against_{SHORT_WINDOW}": ("xg_against", SHORT_WINDOW),
    f"xg_for_{LONG_WINDOW}": ("xg_for", LONG_WINDOW),
    f"xg_against_{LONG_WINDOW}": ("xg_against", LONG_WINDOW),
}

BASE_FEATURES = list(TEAM_STATS) + list(VENUE_STATS) + OTHER_STATS
FEATURE_SETS = {
    "base": BASE_FEATURES,
    "shots": BASE_FEATURES + [f"shots_for_{SHORT_WINDOW}", f"shots_against_{SHORT_WINDOW}"],
    "xg": BASE_FEATURES + [n for n in SHOT_STATS if n.startswith("xg_")],
    "shots_xg": BASE_FEATURES + list(SHOT_STATS),
}
FEATURE_SET = "base"  # chosen on the validation season; see `python -m src.experiment_xg`


def side_columns(names: list[str]) -> list[str]:
    return [f"{side}_{name}" for side in ("home", "away") for name in names]


ALL_PER_TEAM_FEATURES = BASE_FEATURES + list(SHOT_STATS)
PER_TEAM_FEATURES = FEATURE_SETS[FEATURE_SET]
ALL_FEATURE_COLUMNS = side_columns(ALL_PER_TEAM_FEATURES)  # everything written to features.csv
FEATURE_COLUMNS = side_columns(PER_TEAM_FEATURES)          # what the models use
TARGET_COLUMNS = ["outcome", "home_goals", "away_goals"]
ID_COLUMNS = ["match_id", "Date", "League", "Season", "split", "HomeTeam", "AwayTeam"]


def fit_shot_xg(matches: pd.DataFrame) -> tuple[float, float]:
    """Goals per shot on target and per shot off target, fitted on the warm-up season.

    Falls back to the earliest season present (only relevant for small test datasets).
    """
    seasons = matches.loc[matches["Season"].isin(WARMUP_SEASONS), "Season"]
    fit_season = seasons.iloc[0] if len(seasons) else matches["Season"].min()
    m = matches[matches["Season"] == fit_season]
    sot = pd.concat([m["HST"], m["AST"]]).astype(float)
    off = (pd.concat([m["HS"], m["AS"]]).astype(float) - sot).clip(lower=0)
    goals = pd.concat([m["FTHG"], m["FTAG"]]).astype(float)
    reg = LinearRegression(fit_intercept=False, positive=True).fit(np.column_stack([sot, off]), goals)
    return float(reg.coef_[0]), float(reg.coef_[1])


def to_team_matches(matches: pd.DataFrame, xg_coefs: tuple[float, float]) -> pd.DataFrame:
    """Reshape to one row per team per match ("long" format), in chronological order."""
    common = ["match_id", "Date"]
    home = matches[common].assign(
        team=matches["HomeTeam"], is_home=True,
        gf=matches["FTHG"], ga=matches["FTAG"], sot_for=matches["HST"], sot_against=matches["AST"],
        shots_for=matches["HS"], shots_against=matches["AS"],
    )
    away = matches[common].assign(
        team=matches["AwayTeam"], is_home=False,
        gf=matches["FTAG"], ga=matches["FTHG"], sot_for=matches["AST"], sot_against=matches["HST"],
        shots_for=matches["AS"], shots_against=matches["HS"],
    )
    long = pd.concat([home, away], ignore_index=True)
    for col in ["gf", "ga", "sot_for", "sot_against", "shots_for", "shots_against"]:
        long[col] = long[col].astype("float64")
    long["points"] = np.select([long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], 0.0)
    a, b = xg_coefs
    for side in ("for", "against"):
        off_target = (long[f"shots_{side}"] - long[f"sot_{side}"]).clip(lower=0)  # one source row has sot > shots
        long[f"xg_{side}"] = a * long[f"sot_{side}"] + b * off_target
    return long.sort_values(["Date", "match_id", "is_home"]).reset_index(drop=True)


def _past_mean(values: pd.Series, groups: list[pd.Series], window: int) -> pd.Series:
    """Mean of the previous `window` values within each group, excluding the current row."""
    return values.groupby(groups).transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def add_team_history(long: pd.DataFrame) -> pd.DataFrame:
    """Add pre-match rolling statistics to the long table. Requires chronological order."""
    long = long.copy()
    by_team = [long["team"]]
    by_team_venue = [long["team"], long["is_home"]]

    for name, (col, window) in {**TEAM_STATS, **SHOT_STATS}.items():
        long[name] = _past_mean(long[col], by_team, window)
    for name, (col, window) in VENUE_STATS.items():
        long[name] = _past_mean(long[col], by_team_venue, window)

    previous_date = long.groupby("team")["Date"].shift(1)
    long["rest_days"] = (long["Date"] - previous_date).dt.days.clip(upper=MAX_REST_DAYS)
    long["hist_matches"] = long.groupby("team").cumcount().clip(upper=MAX_HISTORY)
    return long


def build_features(matches: pd.DataFrame, xg_coefs: tuple[float, float] | None = None) -> pd.DataFrame:
    """Return one row per match: identifiers, all pre-match features and targets."""
    matches = matches.sort_values(["Date", "match_id"]).reset_index(drop=True)
    long = add_team_history(to_team_matches(matches, xg_coefs or fit_shot_xg(matches)))

    per_team = long.set_index(["match_id", "is_home"])[ALL_PER_TEAM_FEATURES]
    home = per_team.xs(True, level="is_home").add_prefix("home_")
    away = per_team.xs(False, level="is_home").add_prefix("away_")

    out = matches[["match_id", "Date", "League", "Season", "HomeTeam", "AwayTeam"]].copy()
    out.insert(4, "split", assign_split(out["Season"]))
    out = out.join(home, on="match_id").join(away, on="match_id")

    # Targets are kept in clearly named, separate columns and never used as features.
    out["outcome"] = matches["FTR"].map(OUTCOME_LABELS)
    out["home_goals"] = matches["FTHG"].astype(int)
    out["away_goals"] = matches["FTAG"].astype(int)
    return out[ID_COLUMNS + ALL_FEATURE_COLUMNS + TARGET_COLUMNS]


def features_for_fixture(matches: pd.DataFrame, home: str, away: str, date: pd.Timestamp,
                         xg_coefs: tuple[float, float] | None = None) -> pd.DataFrame:
    """Pre-match features (all of them) for a single (possibly hypothetical) fixture on `date`.

    Uses only matches played strictly before `date` and the same code path as the
    training features, so a fixture's features equal those of the real match if it happened.
    """
    history = matches[matches["Date"] < date]
    result_cols = ["FTHG", "FTAG", "HST", "AST", "HS", "AS"]
    fixture = pd.DataFrame([{
        "match_id": int(matches["match_id"].max()) + 1, "Date": date,
        "HomeTeam": home, "AwayTeam": away,
        # Result unknown before kickoff. It's never read: features are shifted, and the fixture is the last row.
        **{c: pd.NA for c in result_cols},
    }]).astype({c: history[c].dtype for c in result_cols})
    coefs = xg_coefs or fit_shot_xg(matches)
    long = add_team_history(to_team_matches(pd.concat([history, fixture], ignore_index=True), coefs))
    per_team = long[long["match_id"] == fixture.loc[0, "match_id"]].set_index("is_home")[ALL_PER_TEAM_FEATURES]
    row = pd.concat([per_team.loc[True].add_prefix("home_"), per_team.loc[False].add_prefix("away_")])
    return row[ALL_FEATURE_COLUMNS].to_frame().T.astype(float)


def load_features(path=FEATURES_FILE) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"], dtype={"Season": str})


def main() -> None:
    matches = load_processed()
    a, b = fit_shot_xg(matches)
    features = build_features(matches, (a, b))
    features.to_csv(FEATURES_FILE, index=False)
    print(f"Wrote {FEATURES_FILE}: {len(features):,} matches x {len(ALL_FEATURE_COLUMNS)} features "
          f"({len(FEATURE_COLUMNS)} used by the models, feature set '{FEATURE_SET}')")
    print(f"Shot-based xG (fitted on {WARMUP_SEASONS[0]}): {a:.3f} per shot on target, {b:.3f} per shot off target\n")
    print(features.groupby("split", sort=False).agg(
        matches=("match_id", "size"), first=("Date", "min"), last=("Date", "max")).to_string())
    missing = features.loc[features["split"] != "warmup", FEATURE_COLUMNS].isna().sum()
    print("\nMissing feature values outside the warm-up season:")
    print(missing[missing > 0].to_string() if missing.any() else "  none")


if __name__ == "__main__":
    main()
