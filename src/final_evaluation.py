"""One-time final evaluation on the untouched test season (2025-26).

Protocol, fixed before this script was first run:
  1. Hyperparameters are the ones selected on the validation season (read from the saved
     validation-stage artifacts). Nothing is tuned here.
  2. Every model is refitted on train + validation (2015-16 .. 2024-25), so it learns from the
     most recent season before the test period.
  3. All models are evaluated once on the test season (2025-26).
  4. The primary model, declared in advance, is the Poisson goals model (outcome probabilities
     from its score matrix). Logistic Regression is the selected classifier.

The refitted primary models are saved as the final artifacts used by `src.predict`.

Usage:
    python -m src.final_evaluation
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")  # write figures to files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor

from src import train_classifier as tc
from src import train_goals_model as tg
from src.evaluate import (CLASS_TO_INDEX, CLASSES, calibration_table, classification_metrics,
                          confusion_table, goals_metrics, per_class_report)
from src.feature_engineering import FEATURE_COLUMNS, load_features

SEED = 42
FINAL_CLASSIFIER_FILE = tc.MODELS_DIR / "final_classifier.joblib"
FINAL_GOALS_FILE = tc.MODELS_DIR / "final_goals.joblib"
FIG_DIR = tc.REPORTS_DIR / "figures"

CLASSIFIER_FACTORIES = {
    "baseline_frequencies": lambda: DummyClassifier(strategy="prior"),
    "logistic_regression": lambda C: tc.make_logistic_regression(C),
    "random_forest": lambda min_samples_leaf: tc.make_random_forest(min_samples_leaf),
    "xgboost": lambda max_depth: tc.make_xgboost(max_depth),
}


def selected_params(family: str) -> dict:
    """Hyperparameters chosen on the validation season."""
    params = tc.load_artifact(tc.MODELS_DIR / f"classifier_{family}.joblib")["params"]
    return {} if family.startswith("baseline") else params


def bootstrap_log_loss_diff(y, proba_a, proba_b, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    loss = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    diff = loss(proba_a) - loss(proba_b)
    means = diff[rng.integers(0, len(y), size=(n, len(y)))].mean(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main() -> None:
    features = load_features()
    fit = features[features["split"].isin(["train", "validation"])].reset_index(drop=True)
    test = features[features["split"] == "test"].reset_index(drop=True)
    X_fit, y_fit = fit[FEATURE_COLUMNS], fit["outcome"].map(CLASS_TO_INDEX).to_numpy()
    X_test, y_test = test[FEATURE_COLUMNS], test["outcome"].map(CLASS_TO_INDEX).to_numpy()
    print(f"Refitting on train+validation: {len(fit):,} matches ({fit['Date'].min().date()} to {fit['Date'].max().date()})")
    print(f"Evaluating on test:            {len(test):,} matches ({test['Date'].min().date()} to {test['Date'].max().date()})\n")

    # --- outcome classifiers
    probas, fitted = {}, {}
    for family, factory in CLASSIFIER_FACTORIES.items():
        params = selected_params(family)
        model = factory(**params).fit(X_fit, y_fit)
        fitted[family] = (model, params)
        probas[family] = tc.predict_proba(model, X_test)

    # --- goals models (baseline + selected Poisson regression)
    goals_params = joblib.load(tg.GOALS_FILE)["params"]
    goal_models = {
        "baseline_mean": {s: DummyRegressor(strategy="mean").fit(X_fit, fit[c]) for s, c in tg.TARGETS.items()},
        "poisson_goals_model": {s: tg.make_poisson_regression(**goals_params).fit(X_fit, fit[c]) for s, c in tg.TARGETS.items()},
    }
    goal_rows = []
    for name, models in goal_models.items():
        lam_h, lam_a = tg.predict_expected_goals(models, X_test)
        matrices = [tg.score_matrix(h, a) for h, a in zip(lam_h, lam_a)]
        if name == "poisson_goals_model":
            probas[name] = np.array([tg.outcome_probabilities(m) for m in matrices])
            primary = (lam_h, lam_a, matrices)
        scores = [tg.most_likely_score(m)[:2] for m in matrices]
        row = {"model": name}
        for side, lam in [("home", lam_h), ("away", lam_a)]:
            row.update({f"{side}_{k}": v for k, v in goals_metrics(test[tg.TARGETS[side]], lam).items()})
        row["exact_score_hit_rate"] = np.mean([s == (h, a) for s, h, a in zip(scores, test["home_goals"], test["away_goals"])])
        goal_rows.append(row)

    # --- report
    outcome_table = pd.DataFrame({name: classification_metrics(y_test, p) for name, p in probas.items()}).T
    goals_table = pd.DataFrame(goal_rows).set_index("model")
    tc.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    outcome_table.to_csv(tc.REPORTS_DIR / "test_outcome_results.csv")
    goals_table.to_csv(tc.REPORTS_DIR / "test_goals_results.csv")

    print("Outcome probabilities on TEST (2025-26):")
    print(outcome_table.astype(float).round(4).to_string())
    print("\nGoals on TEST (2025-26):")
    print(goals_table.round(4).to_string())

    print("\nPaired bootstrap, log-loss difference A - B on test (negative = A better):")
    for a, b in [("poisson_goals_model", "baseline_frequencies"), ("logistic_regression", "baseline_frequencies"),
                 ("poisson_goals_model", "logistic_regression"), ("xgboost", "logistic_regression")]:
        mean, lo, hi = bootstrap_log_loss_diff(y_test, probas[a], probas[b])
        print(f"  {a:21s} vs {b:21s} {mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

    p = probas["poisson_goals_model"]
    print("\nPrimary model (Poisson goals model) - per class:")
    print(per_class_report(y_test, p).round(3).to_string())
    print(confusion_table(y_test, p).to_string())
    print("\nPer league (primary model):")
    for league, idx in test.groupby("League").groups.items():
        m = classification_metrics(y_test[idx], p[idx])
        print(f"  {league}: log loss {m['log_loss']:.4f}, RPS {m['rps']:.4f}, accuracy {m['accuracy']:.3f}")
    actual = np.bincount(y_test, minlength=3) / len(y_test)
    print("\nAverage predicted vs actual share:",
          {c: (round(float(p[:, k].mean()), 3), round(float(actual[k]), 3)) for k, c in enumerate(CLASSES)})
    lam_h, lam_a, matrices = primary
    print(f"Mean expected goals: home {lam_h.mean():.2f} (actual {test['home_goals'].mean():.2f}), "
          f"away {lam_a.mean():.2f} (actual {test['away_goals'].mean():.2f})")

    # --- calibration figure for the primary model and Logistic Regression
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for name, style in [("poisson_goals_model", "s--"), ("logistic_regression", "o-")]:
        cal = calibration_table(y_test, probas[name]).query("n >= 15")
        for ax, cls in zip(axes, CLASSES):
            c = cal[cal["class"] == cls]
            ax.plot(c["predicted"], c["observed"], style, label=name)
    for ax, cls in zip(axes, CLASSES):
        ax.plot([0, 1], [0, 1], color="grey", lw=1)
        ax.set_title(f"{cls} (test 2025-26)"); ax.set_xlabel("Predicted probability"); ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
    axes[0].set_ylabel("Observed frequency"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "calibration_test.png", dpi=120); plt.close(fig)

    # --- save final artifacts used by the prediction CLI
    data_through = str(fit["Date"].max().date())
    lr_model, lr_params = fitted["logistic_regression"]
    joblib.dump({"model": lr_model, "family": "logistic_regression", "params": lr_params, "classes": CLASSES,
                 "feature_columns": FEATURE_COLUMNS, "trained_on": "train+validation",
                 "trained_through": data_through}, FINAL_CLASSIFIER_FILE)
    joblib.dump({"models": goal_models["poisson_goals_model"], "family": "poisson_regression", "params": goals_params,
                 "feature_columns": FEATURE_COLUMNS, "max_goals": tg.MAX_GOALS, "trained_on": "train+validation",
                 "trained_through": data_through}, FINAL_GOALS_FILE)
    print(f"\nSaved final models (trained through {data_through}): {FINAL_GOALS_FILE.name}, {FINAL_CLASSIFIER_FILE.name}")
    print(f"Hyperparameters: Poisson {json.dumps(goals_params)}, Logistic Regression {json.dumps(lr_params)}")


if __name__ == "__main__":
    main()
