"""Experiment: does averaging the four models beat the Poisson goals model alone?

Each model makes different mistakes: the Poisson model gets probabilities from expected goals,
Logistic Regression fits outcomes directly, Random Forest and XGBoost capture non-linear patterns.
An average of their probabilities is often slightly better calibrated than any one of them.

Design, fixed before the first run:
  * Components, with the hyperparameters already chosen on validation: Poisson goals model
    (score matrix), Logistic Regression, Random Forest, XGBoost. All fitted on the train seasons.
  * PRIMARY variant: the plain average of the four, equal weights. No weights are fitted, so
    the validation season can't be overfitted by the averaging itself.
  * For information: Poisson + Logistic Regression only (the two models the website could run).
  * Decision on validation 2024-25: the primary ensemble replaces the Poisson model's outcome
    probabilities only if its log loss is lower AND the 95% paired-bootstrap interval of the
    difference lies entirely below 0. The test season is not used. The current season is
    reported afterwards, for information.

Usage:
    python -m src.experiment_ensemble
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src import train_classifier as tc
from src import train_goals_model as tg
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.final_evaluation import CLASSIFIER_FACTORIES, bootstrap_log_loss_diff, selected_params

COMPONENTS = ["poisson", "logistic_regression", "random_forest", "xgboost"]
VARIANTS = {"ensemble_all4": COMPONENTS, "ensemble_poisson_logreg": ["poisson", "logistic_regression"]}
PRIMARY = "ensemble_all4"


def component_probabilities(fit: pd.DataFrame, holdout: pd.DataFrame) -> dict[str, np.ndarray]:
    X_fit, X_hold = fit[FEATURE_COLUMNS], holdout[FEATURE_COLUMNS]
    y_fit = fit["outcome"].map(CLASS_TO_INDEX).to_numpy()
    alpha = joblib.load(tg.GOALS_FILE)["params"]["alpha"]
    goals = {s: tg.make_poisson_regression(alpha).fit(X_fit, fit[c]) for s, c in tg.TARGETS.items()}
    lam_h, lam_a = tg.predict_expected_goals(goals, X_hold)
    probas = {"poisson": np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])}
    for family in COMPONENTS[1:]:
        model = CLASSIFIER_FACTORIES[family](**selected_params(family)).fit(X_fit, y_fit)
        probas[family] = tc.predict_proba(model, X_hold)
    return probas


def average(probas: dict[str, np.ndarray], members: list[str]) -> np.ndarray:
    p = np.mean([probas[m] for m in members], axis=0)
    return p / p.sum(axis=1, keepdims=True)


def evaluate(fit: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    y = holdout["outcome"].map(CLASS_TO_INDEX).to_numpy()
    probas = component_probabilities(fit, holdout)
    for name, members in VARIANTS.items():
        probas[name] = average(probas, members)
    rows = {}
    for name, p in probas.items():
        m = classification_metrics(y, p)
        rows[name] = {"log_loss": m["log_loss"], "brier": m["brier"], "rps": m["rps"], "accuracy": m["accuracy"]}
        if name != "poisson":
            d, lo, hi = bootstrap_log_loss_diff(y, p, probas["poisson"])
            rows[name].update({"diff_vs_poisson": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).T.astype(float)


def main() -> None:
    features = load_features()
    train, val = features[features["split"] == "train"], features[features["split"] == "validation"]
    print(f"VALIDATION 2024-25 ({len(val)} matches), all models fitted on the train seasons - this decides\n")
    results = evaluate(train, val)
    tc.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(tc.REPORTS_DIR / "ensemble_experiment.csv")
    print(results.round(4).to_string())
    r = results.loc[PRIMARY]
    adopted = r["diff_vs_poisson"] < 0 and r["ci_high"] < 0
    print(f"\nDecision ({PRIMARY}): " + ("ADOPT - the average beats the Poisson model" if adopted
                                       else "keep the Poisson model (no improvement with a 95% interval below 0)"))

    live = features[features["split"] == "live"]
    if len(live):
        fit = features[features["split"].isin(["train", "validation"])]
        info = evaluate(fit, live)
        print(f"\nFor information only - current season ({len(live)} matches, fitted on train+validation):")
        print(info[["log_loss", "accuracy", "diff_vs_poisson", "ci_low", "ci_high"]].round(4).to_string())


if __name__ == "__main__":
    main()
