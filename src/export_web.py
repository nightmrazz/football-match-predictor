"""Export everything the website needs to make predictions in the browser.

The primary model is a Poisson regression per side: median imputation -> standardisation ->
expected goals = exp(intercept + coef . x). Its parameters are small, so they are exported as
JSON and the page repeats the same arithmetic in JavaScript.

Every feature belongs to one team (form, goals, xG, Elo, rest days...), never to the pairing,
so each team gets two pre-computed vectors: one for playing at home, one for playing away.
The page combines any home vector with any away vector. `web_predict` below is the Python
mirror of the page's code; tests check it against the CLI.

For the match overview the export also carries:
  * factor groups: which features make up "Elo", "points form", "attack"... The page shows how
    each group moves the prediction: the gap P(home win) - P(away win) with the real values,
    minus the same gap with that group set to the training average for both teams
    (`web_explain` is the Python mirror). Home advantage is the gap of two average teams.
  * head-to-head: the last league meetings of every pair of current teams.
  * this season's results, so predictions saved in the browser ("Мой журнал") can be scored.
  * from API Ninjas (only when API_NINJAS_KEY is set): the next FIXTURE_DAYS of fixtures ("Матчи тура")
    and provisional results of matches finished after the football-data.co.uk data ends.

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
H2H_LIMIT = 5

# Factor groups for the overview, by per-team feature name prefix (both teams' values are grouped).
FACTOR_GROUPS = [
    ("elo", "Рейтинг Эло", ("elo",)),
    ("points", "Набранные очки", ("ppg_", "venue_ppg_")),
    ("attack", "Атака: голы, удары, xG", ("gf_", "venue_gf_", "sot_for_", "xg_for_", "shots_for_")),
    ("defence", "Оборона: пропущенные, удары, xG", ("ga_", "venue_ga_", "sot_against_", "xg_against_", "shots_against_")),
    ("schedule", "Отдых и опыт в лиге", ("rest_days", "hist_matches")),
]


def factor_groups(features: list[str]) -> list[dict]:
    groups = [{"key": key, "label": label, "features": [f for f in features if f.startswith(prefixes)]}
              for key, label, prefixes in FACTOR_GROUPS]
    covered = {f for g in groups for f in g["features"]}
    missing = [f for f in features if f not in covered]
    if missing:
        raise ValueError(f"Features without a factor group: {missing}")
    return [g for g in groups if g["features"]]


def head_to_head(matches: pd.DataFrame, league: str, teams: list[str], limit: int = H2H_LIMIT) -> dict:
    """Last `limit` league meetings of every pair of `teams`, newest first: [date, home, away, hg, ag]."""
    m = matches[(matches["League"] == league) & matches["HomeTeam"].isin(teams) & matches["AwayTeam"].isin(teams)]
    m = m.sort_values("Date", ascending=False)
    key = np.where(m["HomeTeam"] < m["AwayTeam"], m["HomeTeam"] + "|" + m["AwayTeam"], m["AwayTeam"] + "|" + m["HomeTeam"])
    out = {}
    for k, g in m.groupby(key, sort=False):
        out[k] = [[str(r.Date.date()), r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG)] for r in g.head(limit).itertuples()]
    return out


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

    teams, leagues, h2h, results = {}, {}, {}, {}
    for league, name in LEAGUES.items():
        current = matches[(matches["League"] == league) & (matches["Season"] == season)]
        names = sorted(set(current["HomeTeam"]) | set(current["AwayTeam"]))
        leagues[league] = {"name": name, "teams": names}
        h2h.update(head_to_head(matches, league, names))
        results[league] = [[str(r.Date.date()), r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG)]
                           for r in current.sort_values("Date").itertuples()]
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
        "factors": factor_groups(PER_TEAM_FEATURES),
        "h2h": h2h,
        "results": results,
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


def _outcomes(export: dict, x: np.ndarray) -> np.ndarray:
    lam = {}
    for side, m in export["model"].items():
        filled = np.where(np.isnan(x), np.array(m["median"]), x)
        lam[side] = float(np.exp(m["intercept"] + ((filled - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"])))
    goals = np.arange(export["max_goals"] + 1)
    matrix = np.outer(_poisson_pmf(goals, lam["home"]), _poisson_pmf(goals, lam["away"]))
    matrix /= matrix.sum()
    return np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()])


def web_explain(export: dict, home: str, away: str) -> dict:
    """Python mirror of the overview's factor effects, in probability points of P(home) - P(away)."""
    x = np.array([np.nan if v is None else v for v in export["teams"][home]["home"] + export["teams"][away]["away"]])
    mean = np.array(export["model"]["home"]["mean"])
    names = export["features"] * 2  # home features, then away features
    gap = lambda p: p[0] - p[2]
    full = gap(_outcomes(export, x))
    effects = {}
    for g in export["factors"]:
        idx = [i for i, n in enumerate(names) if n in g["features"]]
        x_avg = x.copy()
        x_avg[idx] = mean[idx]
        effects[g["key"]] = full - gap(_outcomes(export, x_avg))
    effects["home_advantage"] = gap(_outcomes(export, mean.copy()))
    return effects


FIXTURE_DAYS = 7


def schedule_export(league_matches: pd.DataFrame, data_through: pd.Timestamp, now: pd.Timestamp) -> dict:
    """Upcoming fixtures and provisional results in the site's compact format.

    fixtures: [kickoff ISO UTC, home, away] per league, kickoff between now and now + FIXTURE_DAYS.
    live_results: [date, home, away, hg, ag] per league, finished after the football-data data ends.
    """
    lm = league_matches
    upcoming = lm[(lm["status"] == "scheduled") & (lm["start"] > now) & (lm["start"] <= now + pd.Timedelta(days=FIXTURE_DAYS))]
    finished = lm[(lm["status"] == "final") & (lm["start"].dt.tz_localize(None).dt.normalize() > data_through)]
    fixtures, live = {}, {}
    for league in lm["League"].unique():
        f = upcoming[upcoming["League"] == league].sort_values("start")
        fixtures[league] = [[r.start.strftime("%Y-%m-%dT%H:%M:%SZ"), r.home, r.away] for r in f.itertuples()]
        d = finished[finished["League"] == league].sort_values("start")
        live[league] = [[str(r.start.date()), r.home, r.away, int(r.hg), int(r.ag)] for r in d.itertuples()]
    return {"fixtures": fixtures, "live_results": live}


def add_schedule(export: dict, matches: pd.DataFrame) -> dict:
    """Adds API Ninjas fixtures and provisional results; without a key the site simply hides them."""
    try:
        from src.api_ninjas import league_matches
        teams = {lg: v["teams"] for lg, v in export["leagues"].items()}
        extra = schedule_export(league_matches(teams), matches["Date"].max(), pd.Timestamp.now(tz="UTC"))
    except Exception as exc:  # no key or no network: everything else on the site still works
        print(f"Fixtures and provisional results skipped ({type(exc).__name__}: {exc})")
        extra = {"fixtures": {}, "live_results": {}}
    export.update(extra, schedule_updated=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"))
    return export


def main() -> None:
    matches = load_processed()
    export = add_schedule(build_export(matches, tg.load_goals_artifact(FINAL_GOALS_FILE)), matches)
    EXPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_FILE.write_text(json.dumps(export, separators=(",", ":")), encoding="utf-8")
    n = sum(len(lg["teams"]) for lg in export["leagues"].values())
    print(f"Wrote {EXPORT_FILE} ({EXPORT_FILE.stat().st_size / 1024:.0f} KB): {n} teams, "
          f"data through {export['data_through']}, feature set '{export['feature_set']}'; "
          f"{sum(map(len, export['fixtures'].values()))} upcoming fixtures, "
          f"{sum(map(len, export['live_results'].values()))} provisional results")


if __name__ == "__main__":
    main()
