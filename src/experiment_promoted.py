"""Experiment: do promoted teams' second-division records improve early-season predictions?

A newly promoted team often has no recent matches in the league data, so its form features are
missing (filled with the median, i.e. "an average team") or years old. Promoted teams are
usually weaker than average, and how they did in the second division says how much weaker.

Second divisions (football-data.co.uk, same columns): Championship (E1), Segunda (SP2), Serie B
(I2), downloaded to data/external/football-data/ (git-ignored, not redistributed).

Features per team and match, from the PREVIOUS season only (final tables are known before the
new season starts):
    promoted            1 if the team did not play in this league last season
    promoted_lower_ppg  its points per game in the second division last season, minus that
                        division's average (0 for teams that were not promoted)
    promoted_lower_gd   its goal difference per game there (0 for teams that were not promoted)

Design, fixed before the first run:
  * Candidate: the current 36 features + these 3 for both teams (42 features), same model and alpha.
  * Fitted on the train seasons, judged once on validation 2024-25 (three leagues): adopted only
    if the outcome log loss is lower AND the 95% paired-bootstrap interval of the difference lies
    entirely below 0. August-September and matches with a promoted team are reported for
    information. The test season is not used.

Usage:
    python -m src.experiment_promoted
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src import train_goals_model as tg
from src.data_loader import (ALL_SEASONS, download_season, load_processed, load_raw_season, raw_path,
                             validate_matches)
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.experiment_leagues import EXTRA_DIR
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.final_evaluation import bootstrap_log_loss_diff
from src.train_classifier import REPORTS_DIR

LOWER = {"E0": "E1", "SP1": "SP2", "I1": "I2"}
PER_TEAM = ["promoted", "promoted_lower_ppg", "promoted_lower_gd"]
COLS = [f"{side}_{c}" for side in ("home", "away") for c in PER_TEAM]


def load_lower(seasons=ALL_SEASONS) -> pd.DataFrame:
    frames = []
    for league in LOWER.values():
        for season in seasons:
            try:
                download_season(league, season, EXTRA_DIR)
            except Exception as exc:  # a season not published (yet) is skipped, not invented
                print(f"  {league} {season}: not available ({type(exc).__name__})")
                continue
            frames.append(load_raw_season(raw_path(league, season, EXTRA_DIR), league, season))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["FTHG", "FTAG"])
    return validate_matches(df, expected_per_season=None)


def season_tables(matches: pd.DataFrame) -> pd.DataFrame:
    """Per league, season and team: points and goal difference per game."""
    home = matches.assign(team=matches["HomeTeam"], gf=matches["FTHG"], ga=matches["FTAG"])
    away = matches.assign(team=matches["AwayTeam"], gf=matches["FTAG"], ga=matches["FTHG"])
    long = pd.concat([home, away])
    long["pts"] = np.select([long["gf"] > long["ga"], long["gf"] == long["ga"]], [3, 1], 0)
    t = long.groupby(["League", "Season", "team"]).agg(ppg=("pts", "mean"), gd=("gf", "mean"), ga=("ga", "mean"))
    t["gd"] = t["gd"] - t.pop("ga")
    t["ppg_rel"] = t["ppg"] - t.groupby(level=["League", "Season"])["ppg"].transform("mean")
    return t.reset_index()


def previous(season: str) -> str:
    y = int(season[:2]) - 1
    return f"{y:02d}{(y + 1) % 100:02d}"


def promoted_features(top: pd.DataFrame, lower: pd.DataFrame) -> pd.DataFrame:
    """PER_TEAM features for every (League, Season, team) of the top leagues; NaN where unknown."""
    tables = season_tables(lower).set_index(["League", "Season", "team"])
    teams = pd.concat([top[["League", "Season", "HomeTeam"]].rename(columns={"HomeTeam": "team"}),
                       top[["League", "Season", "AwayTeam"]].rename(columns={"AwayTeam": "team"})]).drop_duplicates()
    played = set(map(tuple, teams[["League", "Season", "team"]].to_numpy()))
    first_season = teams["Season"].min()
    rows = []
    for lg, season, team in teams.itertuples(index=False):
        if season == first_season:  # no previous season in the data: unknown
            rows.append((lg, season, team, np.nan, np.nan, np.nan))
            continue
        prev = previous(season)
        if (lg, prev, team) in played:
            rows.append((lg, season, team, 0.0, 0.0, 0.0))
            continue
        key = (LOWER[lg], prev, team)
        ppg, gd = (tables.loc[key, "ppg_rel"], tables.loc[key, "gd"]) if key in tables.index else (0.0, 0.0)
        rows.append((lg, season, team, 1.0, float(ppg), float(gd)))
    return pd.DataFrame(rows, columns=["League", "Season", "team"] + PER_TEAM)


def add_features(features: pd.DataFrame, pf: pd.DataFrame) -> pd.DataFrame:
    out = features
    for side, col in (("home", "HomeTeam"), ("away", "AwayTeam")):
        part = pf.rename(columns={"team": col, **{c: f"{side}_{c}" for c in PER_TEAM}})
        out = out.merge(part, on=["League", "Season", col], how="left")
    return out


def proba(fit, holdout, columns, alpha):
    models = {s: tg.make_poisson_regression(alpha).fit(fit[columns], fit[c]) for s, c in tg.TARGETS.items()}
    lam_h, lam_a = tg.predict_expected_goals(models, holdout[columns])
    return np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])


def ll(y, p) -> float:
    return classification_metrics(y, p)["log_loss"]


def main() -> None:
    top = load_processed()
    print("Second divisions:")
    lower = load_lower()
    print(f"  {len(lower):,} matches: " + ", ".join(f"{k} {v}" for k, v in lower.groupby("League").size().items()))
    pf = promoted_features(top, lower)
    found = pf[(pf["promoted"] == 1)]
    print(f"  promoted team-seasons: {len(found)}, with a second-division record last season: "
          f"{(found['promoted_lower_ppg'] != 0).sum()}\n")

    features = add_features(load_features(), pf)
    alpha = joblib.load(tg.GOALS_FILE)["params"]["alpha"]
    train, val = features[features["split"] == "train"], features[features["split"] == "validation"]
    y = val["outcome"].map(CLASS_TO_INDEX).to_numpy()
    p_cur = proba(train, val, FEATURE_COLUMNS, alpha)
    p_new = proba(train, val, FEATURE_COLUMNS + COLS, alpha)
    d, lo, hi = bootstrap_log_loss_diff(y, p_new, p_cur)
    adopted = d < 0 and hi < 0
    print(f"VALIDATION 2024-25 ({len(val)} matches), Poisson alpha={alpha}:")
    print(f"  current 36 features     log loss {ll(y, p_cur):.4f}")
    print(f"  + promoted-team record  log loss {ll(y, p_new):.4f}")
    print(f"  difference {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    early = val["Date"].dt.month.isin([8, 9]).to_numpy()
    with_promoted = ((val["home_promoted"] == 1) | (val["away_promoted"] == 1)).to_numpy()
    for label, mask in [("August-September", early), ("matches with a promoted team", with_promoted),
                        ("promoted team, August-September", early & with_promoted)]:
        print(f"    {label} ({mask.sum()}): {ll(y[mask], p_cur[mask]):.4f} -> {ll(y[mask], p_new[mask]):.4f}")
    print("\nDecision:", "ADOPT promoted-team features" if adopted
          else "keep the current features (no improvement with a 95% interval below 0)")

    rows = [{"split": "validation", "current": ll(y, p_cur), "candidate": ll(y, p_new), "diff": d,
             "ci_low": lo, "ci_high": hi, "adopted": adopted}]
    live = features[features["split"] == "live"]
    if len(live):
        fit = features[features["split"].isin(["train", "validation"])]
        yl = live["outcome"].map(CLASS_TO_INDEX).to_numpy()
        a, b = proba(fit, live, FEATURE_COLUMNS, alpha), proba(fit, live, FEATURE_COLUMNS + COLS, alpha)
        d2, lo2, hi2 = bootstrap_log_loss_diff(yl, b, a)
        print(f"\nFor information only - current season ({len(live)} matches): {ll(yl, a):.4f} -> {ll(yl, b):.4f}  "
              f"diff {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]")
        rows.append({"split": "live (info)", "current": ll(yl, a), "candidate": ll(yl, b), "diff": d2, "ci_low": lo2, "ci_high": hi2})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "promoted_experiment.csv", index=False)


if __name__ == "__main__":
    main()
