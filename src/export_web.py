"""Export everything the website needs to make predictions in the browser.

The primary model is a Poisson regression per side: median imputation -> standardisation ->
expected goals = exp(intercept + coef . x). Its parameters are small, so they are exported as
JSON and the page repeats the same arithmetic in JavaScript.

Every feature belongs to one team (form, goals, xG, Elo, rest days...), never to the pairing,
so each team gets two pre-computed vectors: one for playing at home, one for playing away.
The page combines any home vector with any away vector. `web_predict` below is the Python
mirror of the page's code; tests check it against the CLI.

Usage:
    python -m src.export_web
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import train_goals_model as tg
from src.data_loader import CURRENT_SEASON, LEAGUES, PROJECT_ROOT, load_processed
from src.feature_engineering import FEATURE_SET, PER_TEAM_FEATURES, features_for_fixture, fit_shot_xg
from src.final_evaluation import FINAL_GOALS_FILE

SITE_DIR = PROJECT_ROOT / "site"
EXPORT_FILE = SITE_DIR / "data" / "model.json"


def _side_model(pipeline) -> dict:
    imputer, scaler, reg = pipeline[0], pipeline[1], pipeline[-1]
    return {
        "median": imputer.statistics_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": reg.coef_.tolist(),
        "intercept": float(reg.intercept_),
    }


def _vector(row: pd.Series, side: str) -> list[float | None]:
    values = [row[f"{side}_{name}"] for name in PER_TEAM_FEATURES]
    return [None if pd.isna(v) else round(float(v), 6) for v in values]


def build_export(matches: pd.DataFrame, goals_artifact: dict) -> dict:
    last_date = matches["Date"].max()
    as_of = last_date + pd.Timedelta(days=1)  # same default as the CLI: "as if played next"
    season = CURRENT_SEASON if (matches["Season"] == CURRENT_SEASON).any() else matches["Season"].max()
    coefs = fit_shot_xg(matches)

    teams, leagues = {}, {}
    for league, name in LEAGUES.items():
        current = matches[(matches["League"] == league) & (matches["Season"] == season)]
        names = sorted(set(current["HomeTeam"]) | set(current["AwayTeam"]))
        leagues[league] = {"name": name, "teams": names}
        # Pair each team with the next one in a cycle: one fixture gives the home vector of the
        # first team and the away vector of the second, so every team gets both with n calls.
        for i, home in enumerate(names):
            away = names[(i + 1) % len(names)]
            row = features_for_fixture(matches, home, away, as_of, coefs).iloc[0]
            teams.setdefault(home, {"league": league})["home"] = _vector(row, "home")
            teams.setdefault(away, {"league": league})["away"] = _vector(row, "away")

    models = goals_artifact["models"]
    return {
        "data_through": str(last_date.date()),
        "season": season,
        "trained_through": goals_artifact["trained_through"],
        "feature_set": FEATURE_SET,
        "features": PER_TEAM_FEATURES,
        "max_goals": int(goals_artifact["max_goals"]),
        "model": {"home": _side_model(models["home"]), "away": _side_model(models["away"])},
        "leagues": leagues,
        "teams": teams,
    }


def _poisson_pmf(k: np.ndarray, lam: float) -> np.ndarray:
    log_fact = np.array([np.sum(np.log(np.arange(1, i + 1))) for i in k])
    return np.exp(k * np.log(lam) - lam - log_fact)


def web_predict(export: dict, home: str, away: str) -> dict:
    """Python mirror of the website's JavaScript. Deliberately uses only the exported JSON."""
    x = np.array([np.nan if v is None else v for v in export["teams"][home]["home"] + export["teams"][away]["away"]])
    lam = {}
    for side, m in export["model"].items():
        filled = np.where(np.isnan(x), np.array(m["median"]), x)
        z = (filled - np.array(m["mean"])) / np.array(m["scale"])
        lam[side] = float(np.exp(m["intercept"] + z @ np.array(m["coef"])))
    goals = np.arange(export["max_goals"] + 1)
    matrix = np.outer(_poisson_pmf(goals, lam["home"]), _poisson_pmf(goals, lam["away"]))
    matrix /= matrix.sum()
    return {
        "expected_goals": (lam["home"], lam["away"]),
        "probabilities": np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()]),
        "matrix": matrix,
    }


def main() -> None:
    export = build_export(load_processed(), tg.load_goals_artifact(FINAL_GOALS_FILE))
    EXPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_FILE.write_text(json.dumps(export, separators=(",", ":")), encoding="utf-8")
    n = sum(len(lg["teams"]) for lg in export["leagues"].values())
    print(f"Wrote {EXPORT_FILE} ({EXPORT_FILE.stat().st_size / 1024:.0f} KB): {n} teams, "
          f"data through {export['data_through']}, feature set '{export['feature_set']}'")


if __name__ == "__main__":
    main()
