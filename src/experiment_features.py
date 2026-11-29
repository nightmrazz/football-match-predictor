"""Experiment: do extra feature sets (shot volume, shot-based xG, Elo ratings) improve the models?

Decision rule, fixed before the first run:
    A feature set replaces the current one ("base") only if, on the VALIDATION season,
    the primary model's outcome log loss is lower AND the 95% paired-bootstrap interval
    of the difference lies entirely below 0. Otherwise the simpler "base" set stays.

Models and hyperparameters are the ones already selected (Poisson regression alpha=0.001,
Logistic Regression C=0.01); only the feature set changes. The test season is not used.
The current season (2026-27) is reported afterwards for information only: it played no part
in the decision.

Usage:
    python -m src.experiment_features
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import train_classifier as tc
from src import train_goals_model as tg
from src.evaluate import CLASS_TO_INDEX, classification_metrics, goals_metrics
from src.feature_engineering import FEATURE_SETS, load_features, side_columns
from src.final_evaluation import bootstrap_log_loss_diff

BASELINE = "base"


def evaluate(fit: pd.DataFrame, holdout: pd.DataFrame, columns: list[str]) -> tuple[dict, np.ndarray]:
    y = holdout["outcome"].map(CLASS_TO_INDEX).to_numpy()
    goals = {s: tg.make_poisson_regression(alpha=0.001).fit(fit[columns], fit[c]) for s, c in tg.TARGETS.items()}
    lam_h, lam_a = tg.predict_expected_goals(goals, holdout[columns])
    proba = np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])
    clf = tc.make_logistic_regression(C=0.01).fit(fit[columns], fit["outcome"].map(CLASS_TO_INDEX))
    m = classification_metrics(y, proba)
    row = {
        "poisson_log_loss": m["log_loss"], "poisson_rps": m["rps"], "poisson_accuracy": m["accuracy"],
        "home_goals_deviance": goals_metrics(holdout["home_goals"], lam_h)["poisson_deviance"],
        "away_goals_deviance": goals_metrics(holdout["away_goals"], lam_a)["poisson_deviance"],
        "logreg_log_loss": classification_metrics(y, tc.predict_proba(clf, holdout[columns]))["log_loss"],
    }
    return row, proba


def run(fit: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    y = holdout["outcome"].map(CLASS_TO_INDEX).to_numpy()
    rows, probas = {}, {}
    for name, per_team in FEATURE_SETS.items():
        rows[name], probas[name] = evaluate(fit, holdout, side_columns(per_team))
        rows[name]["n_features"] = len(per_team) * 2
    for name in FEATURE_SETS:
        diff, lo, hi = bootstrap_log_loss_diff(y, probas[name], probas[BASELINE])
        rows[name].update({"diff_vs_base": diff, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).T


def main() -> None:
    features = load_features()
    train, val = features[features["split"] == "train"], features[features["split"] == "validation"]

    print("VALIDATION 2024-25 (trained on train) - this decides\n")
    results = run(train, val)
    tc.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(tc.REPORTS_DIR / "feature_experiment_validation.csv")
    print(results.astype(float).round(4).to_string())

    passed = results[(results["diff_vs_base"] < 0) & (results["ci_high"] < 0)]
    winner = passed["poisson_log_loss"].astype(float).idxmin() if len(passed) else BASELINE
    print(f"\nDecision: feature set '{winner}'"
          + ("" if len(passed) else " (no set beat 'base' with a 95% interval below 0)"))

    live = features[features["split"] == "live"]
    if len(live):
        fit = features[features["split"].isin(["train", "validation"])]
        print(f"\nFor information only - current season 2026-27, {len(live)} matches (trained on train+validation)\n")
        info = run(fit, live)
        info.to_csv(tc.REPORTS_DIR / "feature_experiment_live.csv")
        print(info[["poisson_log_loss", "poisson_accuracy", "logreg_log_loss", "diff_vs_base", "ci_low", "ci_high"]]
              .astype(float).round(4).to_string())


if __name__ == "__main__":
    main()
