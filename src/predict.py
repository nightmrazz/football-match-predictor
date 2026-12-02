"""Predict a single match from historical data and the final trained models.

Examples:
    python -m src.predict --home "Arsenal" --away "Chelsea"
    python -m src.predict --home "Barcelona" --away "Real Madrid" --date 2025-10-26
    python -m src.predict --list-teams

Without --date, features use ALL matches in the dataset, including the current season up to the
last `python -m src.data_loader update`, as if the match were played next. It knows nothing about
transfers, injuries or line-ups.
With --date, features use only matches before that date (a retrospective prediction). If the
fixture really happened, the actual result is shown for comparison.

Predictions of matches not yet in the data are added to the prediction journal
(reports/prediction_journal.csv; score them later with `python -m src.journal`). Use --no-log to skip.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import train_goals_model as tg
from src.data_loader import LEAGUES, load_processed
from src.evaluate import CLASSES, check_probabilities
from src.feature_engineering import FEATURE_COLUMNS, features_for_fixture
from src.final_evaluation import FINAL_CLASSIFIER_FILE, FINAL_GOALS_FILE
from src.train_classifier import load_artifact, predict_proba

STALE_AFTER_DAYS = 180


class PredictionError(ValueError):
    """A prediction can't be made for the requested input."""


@dataclass
class Prediction:
    home: str
    away: str
    as_of: pd.Timestamp
    probabilities: np.ndarray           # HOME_WIN, DRAW, AWAY_WIN from the Poisson score matrix (primary)
    classifier_probabilities: np.ndarray  # same, from Logistic Regression (comparison)
    expected_goals: tuple[float, float]
    top_scores: list[tuple[int, int, float]]
    warnings: list[str]
    # Shot-based xG over the last 5 matches: side -> (for, against).
    xg_form: dict[str, tuple[float, float]]
    elo: tuple[float, float]  # pre-match Elo ratings (home, away)


def resolve_team(name: str, teams: list[str]) -> str:
    """Exact (case-insensitive) team name, or a helpful error with close matches."""
    lookup = {t.lower(): t for t in teams}
    if name.strip().lower() in lookup:
        return lookup[name.strip().lower()]
    close = difflib.get_close_matches(name, teams, n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else " Use --list-teams to see supported teams."
    raise PredictionError(
        f"Team '{name}' is not in the data (Premier League, La Liga and Serie A since 2014-15). "
        f"Its statistics can't be invented.{hint}")


def team_league(matches: pd.DataFrame, team: str, before: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    played = matches[((matches["HomeTeam"] == team) | (matches["AwayTeam"] == team)) & (matches["Date"] < before)]
    if played.empty:
        raise PredictionError(f"{team} has no matches before {before.date()}, so there is no history to predict from.")
    last = played.iloc[-1]
    return last["League"], last["Date"]


def predict_match(home: str, away: str, date: str | None = None, matches: pd.DataFrame | None = None,
                  goals_artifact: dict | None = None, classifier_artifact: dict | None = None, n_scores: int = 5) -> Prediction:
    matches = load_processed() if matches is None else matches
    teams = sorted(set(matches["HomeTeam"]) | set(matches["AwayTeam"]))
    home, away = resolve_team(home, teams), resolve_team(away, teams)
    if home == away:
        raise PredictionError("Home and away team must be different.")

    last_date = matches["Date"].max()
    as_of = pd.Timestamp(date) if date else last_date + pd.Timedelta(days=1)
    warnings = []

    home_league, home_last = team_league(matches, home, as_of)
    away_league, away_last = team_league(matches, away, as_of)
    if home_league != away_league:
        raise PredictionError(
            f"{home} ({LEAGUES[home_league]}) and {away} ({LEAGUES[away_league]}) play in different leagues. "
            "The models were trained on league matches only and can't compare teams across leagues.")
    for team, last in [(home, home_last), (away, away_last)]:
        if (as_of - last).days > STALE_AFTER_DAYS:
            warnings.append(f"{team}'s most recent match in the data was {last.date()} "
                            f"({(as_of - last).days} days earlier); its statistics may be out of date (e.g. relegation).")

    goals_artifact = goals_artifact or tg.load_goals_artifact(FINAL_GOALS_FILE)
    classifier_artifact = classifier_artifact or load_artifact(FINAL_CLASSIFIER_FILE)
    trained_through = pd.Timestamp(goals_artifact["trained_through"])
    if as_of <= trained_through:
        warnings.append(f"This date is inside the models' training period (through {trained_through.date()}). "
                        "The models may have seen this match's result, so this is not a fair test of accuracy.")

    all_features = features_for_fixture(matches, home, away, as_of)
    X = all_features[FEATURE_COLUMNS]
    xg_form = {side: (float(all_features[f"{side}_xg_for_5"].iloc[0]), float(all_features[f"{side}_xg_against_5"].iloc[0]))
               for side in ("home", "away")}
    elo = (float(all_features["home_elo"].iloc[0]), float(all_features["away_elo"].iloc[0]))
    lam_h, lam_a = (float(v[0]) for v in tg.predict_expected_goals(goals_artifact["models"], X))
    matrix = tg.score_matrix(lam_h, lam_a, goals_artifact["max_goals"])
    order = np.argsort(matrix, axis=None)[::-1][:n_scores]
    top_scores = [(int(i), int(j), float(matrix[i, j])) for i, j in zip(*np.unravel_index(order, matrix.shape))]

    return Prediction(
        home=home, away=away, as_of=as_of,
        probabilities=check_probabilities(tg.outcome_probabilities(matrix)[None, :])[0],
        classifier_probabilities=check_probabilities(predict_proba(classifier_artifact["model"], X))[0],
        expected_goals=(lam_h, lam_a), top_scores=top_scores, warnings=warnings, xg_form=xg_form, elo=elo,
    )


def actual_result(matches: pd.DataFrame, p: Prediction) -> str | None:
    hit = matches[(matches["Date"] == p.as_of) & (matches["HomeTeam"] == p.home) & (matches["AwayTeam"] == p.away)]
    return None if hit.empty else f"{p.home} {hit.iloc[0]['FTHG']}-{hit.iloc[0]['FTAG']} {p.away}"


def format_prediction(p: Prediction, matches: pd.DataFrame) -> str:
    last_date = matches["Date"].max()
    if p.as_of > last_date:
        mode = (f"Based on league results through {last_date.date()}, as if the match were played next.\n"
                "Transfers, injuries and line-ups are not included. Run `python -m src.data_loader update` "
                "for the latest results.")
    else:
        mode = f"Retrospective prediction: uses only matches played before {p.as_of.date()}."
    labels = {"HOME_WIN": f"{p.home} win", "DRAW": "Draw", "AWAY_WIN": f"{p.away} win"}
    lines = [f"\n{p.home} (home) vs {p.away} (away)", mode, "",
             "Outcome probabilities (Poisson goals model)   [Logistic Regression for comparison]"]
    for k, c in enumerate(CLASSES):
        lines.append(f"  {labels[c]:28s} {p.probabilities[k]:6.1%}        [{p.classifier_probabilities[k]:6.1%}]")
    lines += ["", "Expected goals (average over many hypothetical replays, not a score):",
              f"  {p.home:28s} {p.expected_goals[0]:.2f}", f"  {p.away:28s} {p.expected_goals[1]:.2f}", "",
              "Most likely exact scores:"]
    lines += [f"  {h}-{a}   {prob:5.1%}" for h, a, prob in p.top_scores]
    lines.append(f"  (Even the most likely score has only a {p.top_scores[0][2]:.0%} chance.)")
    lines += ["", "Team strength (Elo rating; league average about 1500, home advantage worth 65 points):"]
    lines += [f"  {p.home:28s} {p.elo[0]:.0f}", f"  {p.away:28s} {p.elo[1]:.0f}"]
    lines += ["", "Recent chance creation, last 5 matches (shot-based xG per match):"]
    for side, team in [("home", p.home), ("away", p.away)]:
        xg_for, xg_against = p.xg_form[side]
        lines.append(f"  {team:28s} created {xg_for:.2f}, conceded {xg_against:.2f}")
    result = actual_result(matches, p)
    if result:
        lines += ["", f"Actual result: {result}"]
    lines += [f"\nWarning: {w}" for w in p.warnings]
    lines.append("\nFootball is highly uncertain: these are probability estimates, not guarantees.")
    return "\n".join(lines)


def european_schedule(p: Prediction) -> str:
    """Context only: European fixtures around now (API Ninjas). The model does not use them; a test
    on 2022-2025 found no improvement (src/experiment_europe.py)."""
    try:
        from src.api_ninjas import european_matches, schedule_note
        euro = european_matches()
    except Exception as exc:  # no key, no network: the prediction itself doesn't depend on this
        return f"\nEuropean fixtures unavailable ({type(exc).__name__})."
    now = pd.Timestamp.now(tz="UTC")
    lines = [f"  {team:28s} {schedule_note(team, now, euro) or 'not in Europe this season'}" for team in (p.home, p.away)]
    return ("\nEuropean fixtures (context only, not used by the model; it showed no gain in testing):\n"
            + "\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", help="Home team, as spelled in the data (e.g. 'Man United')")
    parser.add_argument("--away", help="Away team")
    parser.add_argument("--date", help="YYYY-MM-DD: only use matches before this date (retrospective prediction)")
    parser.add_argument("--list-teams", action="store_true", help="List supported team names and exit")
    parser.add_argument("--no-log", action="store_true", help="Don't add this prediction to the journal")
    args = parser.parse_args(argv)

    matches = load_processed()
    if args.list_teams:
        recent = matches[matches["Season"] == matches["Season"].max()]
        for league, name in LEAGUES.items():
            teams = sorted(set(recent.loc[recent["League"] == league, "HomeTeam"]))
            print(f"{name} ({recent['Season'].max()}): {', '.join(teams)}")
        print("\nTeams from earlier seasons are also supported; names follow football-data.co.uk spelling.")
        return 0
    if not args.home or not args.away:
        parser.error("--home and --away are required (or use --list-teams)")
    try:
        prediction = predict_match(args.home, args.away, args.date, matches)
    except (PredictionError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(format_prediction(prediction, matches))
    last_date = matches["Date"].max()
    if prediction.as_of > last_date:
        print(european_schedule(prediction))
    if not args.no_log and prediction.as_of > last_date:  # retrospective predictions are never logged
        from src.journal import JOURNAL_FILE, log_prediction
        log_prediction(prediction, last_date, team_league(matches, prediction.home, prediction.as_of)[0])
        print(f"\nSaved to the prediction journal ({JOURNAL_FILE.name}); "
              "after the match run `python -m src.journal` to score it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
