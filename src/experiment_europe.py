"""Experiment: does a midweek European match change a team's league result?

The model knows the days since a team's previous LEAGUE match, but not that it played in the
Champions League, Europa League or Conference League in between, or has such a match coming up
(and may rotate). European fixtures come from API-Football (free plan: 2022/23-2024/25); for
live predictions the current season's are available free from API Ninjas.

Features per team and league match (known when the fixtures are published, weeks in advance):
    europe_before   1 if the team played a European match in the 4 days before kickoff
    europe_after    1 if the team plays a European match in the 4 days after kickoff

Design, fixed before the first run (the same scheme as the line-up experiment):
  * Base prediction: the project's Poisson goals model refitted for each season on all earlier
    seasons only (out-of-sample).
  * Per-side Poisson adjustment models on log(base expected goals) + both teams' flags, fitted
    on 2022/23 + 2023/24 and tested once on 2024/25 (the validation season):
        recalibrated   log(base) only (the reference)
        europe         + europe_before, europe_after of both teams
  * Rule: "europe" is adopted only if its log loss beats "recalibrated" AND the 95% paired
    bootstrap interval of the difference lies entirely below 0. Test season 2025-26 untouched.

Usage:
    python -m src.api_football download   # the European fixtures are fetched first
    python -m src.experiment_europe
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.api_football import EUROPEAN_IDS, FREE_SEASONS, OUT_DIR
from src.experiment_api_lineups import (FIT_SEASONS, TEST_SEASON, load_api, map_to_project,
                                        out_of_sample_base, run_variants)
from src.feature_engineering import load_features
from src.train_classifier import REPORTS_DIR

WINDOW_HOURS = 4 * 24
EUROPE_COLS = ["europe_before", "europe_after"]
VARIANTS = {"recalibrated": [], "europe": EUROPE_COLS}


def load_european(out_dir=OUT_DIR) -> pd.DataFrame:
    """(team_id, kickoff) of every European match that was played or scheduled."""
    rows, missing = [], []
    for season in FREE_SEASONS:
        for name, cid in EUROPEAN_IDS.items():
            path = out_dir / f"europe_{cid}_{season}.json"
            if not path.exists():
                missing.append(f"{name} {season}")
                continue
            for f in json.loads(path.read_text(encoding="utf-8"))["response"]:
                if f["fixture"]["status"]["short"] in ("PST", "CANC", "ABD"):
                    continue
                for side in ("home", "away"):
                    rows.append({"team_id": f["teams"][side]["id"], "kickoff": f["fixture"]["timestamp"]})
    if missing:
        raise FileNotFoundError(f"European fixtures not downloaded yet: {', '.join(missing)}")
    return pd.DataFrame(rows)


def europe_flags(fixtures: pd.DataFrame, european: pd.DataFrame, window_hours: int = WINDOW_HOURS) -> pd.DataFrame:
    """europe_before / europe_after for both sides of every league fixture."""
    by_team = {t: np.sort(g["kickoff"].to_numpy()) for t, g in european.groupby("team_id")}
    w = window_hours * 3600
    out = fixtures[["fixture"]].copy()
    for side in ("home", "away"):
        before, after = [], []
        for team, ko in zip(fixtures[f"{side}_id"], fixtures["kickoff"]):
            times = by_team.get(team, np.array([]))
            before.append(float(((times < ko) & (times >= ko - w)).any()))
            after.append(float(((times > ko) & (times <= ko + w)).any()))
        out[f"{side}_europe_before"], out[f"{side}_europe_after"] = before, after
    return out


def main() -> None:
    fixtures, _, _ = load_api()
    european = load_european()
    features = load_features()
    base = out_of_sample_base(features, sorted(fixtures["Season"].unique()))
    mapping = map_to_project(fixtures, base)
    df = (fixtures.merge(mapping, on="fixture").merge(europe_flags(fixtures, european), on="fixture")
          .merge(base[["match_id", "Season", "outcome", "home_goals", "away_goals", "base_home", "base_away"]],
                 on="match_id", suffixes=("_api", "")))
    print(f"League fixtures {len(fixtures)}, matched to our data {len(df)} "
          f"(lowest name similarity {mapping['name_match'].min():.2f}); European matches {len(european) // 2}")
    for c in EUROPE_COLS:
        print(f"  {c}: home side {df[f'home_{c}'].mean():.1%}, away side {df[f'away_{c}'].mean():.1%} of matches")

    train, test = df[df["Season"].isin(FIT_SEASONS)], df[df["Season"] == TEST_SEASON]
    print(f"\nFit {len(train)} matches ({', '.join(FIT_SEASONS)}), test {len(test)} ({TEST_SEASON})")
    results = run_variants(train, test, VARIANTS).astype(float)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "europe_experiment.csv")
    print(results.round(4).to_string())
    r = results.loc["europe"]
    adopted = r["diff_vs_recalibrated"] < 0 and r["ci_high"] < 0
    print("\nDecision:", "European congestion ADDS value" if adopted
          else "no improvement with a 95% interval below 0")

    # For information: how teams with a European match around the weekend actually did.
    for side in ("home", "away"):
        for c in EUROPE_COLS:
            part = df[df[f"{side}_{c}"] == 1]
            if len(part):
                goals = part[f"{side}_goals"].mean() / part[f"base_{side}"].mean()
                print(f"  {side} team with {c}: {len(part)} matches, scored {goals:.2f}x the base model's expectation")


if __name__ == "__main__":
    main()
