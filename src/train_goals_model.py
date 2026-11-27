"""Train expected-goals models and turn them into scoreline probabilities.

Two regressors are trained, one for home goals and one for away goals, each predicting the
expected number of goals (lambda). Assuming goals follow independent Poisson distributions:

    P(home = i, away = j) = Poisson(i; lambda_home) * Poisson(j; lambda_away)

From this score matrix we get the most likely exact score and home/draw/away probabilities.

Assumptions and limitations of this Poisson approach:
  * goals arrive independently at a constant rate during a match (no game-state effects);
  * home and away goals are independent (EDA: correlation -0.085, so a mild simplification);
  * variance = mean (EDA: variance/mean ~1.13-1.15, mild overdispersion);
  * the independent Poisson model is known to slightly underestimate draws (e.g. 0-0, 1-1).

Expected goals (a continuous average such as 1.43) are NOT the same as the most likely score:
the mode of the score matrix is often lower than rounded expected goals, e.g. 1-1 or 1-0.

Usage:
    python -m src.train_goals_model
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import CLASS_TO_INDEX, classification_metrics, goals_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.preprocessing import get_split
from src.train_classifier import MODELS_DIR, REPORTS_DIR, SEED

GOALS_FILE = MODELS_DIR / "goals.joblib"
MAX_GOALS = 10  # score matrix covers 0..10 goals per side; the remaining tail probability is negligible
TARGETS = {"home": "home_goals", "away": "away_goals"}


def make_poisson_regression(alpha: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PoissonRegressor(alpha=alpha, max_iter=1000))


def make_gradient_boosting(max_depth: int):
    return HistGradientBoostingRegressor(loss="poisson", max_depth=max_depth, learning_rate=0.03,
                                         max_iter=300, random_state=SEED)


CANDIDATES = {
    "baseline_mean": [({}, lambda: DummyRegressor(strategy="mean"))],
    "poisson_regression": [({"alpha": a}, lambda a=a: make_poisson_regression(a)) for a in (0.001, 0.01, 0.1)],
    "gradient_boosting_poisson": [({"max_depth": d}, lambda d=d: make_gradient_boosting(d)) for d in (2, 3)],
}


# --------------------------------------------------------------------------- score matrix


def score_matrix(lambda_home: float, lambda_away: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """matrix[i, j] = P(home scores i, away scores j), renormalised to sum to 1."""
    goals = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(goals, lambda_home), poisson.pmf(goals, lambda_away))
    return matrix / matrix.sum()


def outcome_probabilities(matrix: np.ndarray) -> np.ndarray:
    """[P(home win), P(draw), P(away win)] from a score matrix."""
    return np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()])


def most_likely_score(matrix: np.ndarray) -> tuple[int, int, float]:
    i, j = np.unravel_index(np.argmax(matrix), matrix.shape)
    return int(i), int(j), float(matrix[i, j])


def predict_expected_goals(models: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return models["home"].predict(X), models["away"].predict(X)


# --------------------------------------------------------------------------- training


def train_and_compare(features: pd.DataFrame):
    train, val = get_split(features, "train"), get_split(features, "validation")
    y_val_outcome = val["outcome"].map(CLASS_TO_INDEX).to_numpy()

    rows, best = [], {}
    for family, candidates in CANDIDATES.items():
        for params, build in candidates:
            models = {side: build().fit(train[FEATURE_COLUMNS], train[col]) for side, col in TARGETS.items()}
            lam_h, lam_a = predict_expected_goals(models, val[FEATURE_COLUMNS])
            row = {"model": family, "params": json.dumps(params)}
            for side, lam in [("home", lam_h), ("away", lam_a)]:
                row.update({f"{side}_{k}": v for k, v in goals_metrics(val[TARGETS[side]], lam).items()})
            row["mean_poisson_deviance"] = (row["home_poisson_deviance"] + row["away_poisson_deviance"]) / 2

            # How good are the outcome probabilities implied by the score matrix?
            matrices = [score_matrix(h, a) for h, a in zip(lam_h, lam_a)]
            outcome_metrics = classification_metrics(y_val_outcome, np.array([outcome_probabilities(m) for m in matrices]))
            row.update({f"outcome_{k}": outcome_metrics[k] for k in ("log_loss", "brier", "rps")})
            scores = [most_likely_score(m)[:2] for m in matrices]
            row["exact_score_hit_rate"] = np.mean([s == (h, a) for s, h, a in zip(scores, val["home_goals"], val["away_goals"])])
            rows.append(row)

            if family not in best or row["mean_poisson_deviance"] < best[family][2]["mean_poisson_deviance"]:
                best[family] = (models, params, row)
            print(f"  {family:26s} {json.dumps(params):18s} val mean Poisson deviance {row['mean_poisson_deviance']:.4f}")
    return pd.DataFrame(rows), best


def load_goals_artifact(path: Path = GOALS_FILE) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.train_goals_model` first.")
    artifact = joblib.load(path)
    if artifact["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Model was trained with different features; retrain it.")
    return artifact


def main() -> None:
    features = load_features()
    print("Training goals models on train split, evaluating on validation split (test split untouched)\n")
    results, best = train_and_compare(features)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "goals_validation.csv", index=False)

    learned = {f: v for f, v in best.items() if not f.startswith("baseline")}
    winner = min(learned, key=lambda f: learned[f][2]["mean_poisson_deviance"])
    models, params, row = learned[winner]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "family": winner, "params": params, "feature_columns": FEATURE_COLUMNS,
                 "max_goals": MAX_GOALS, "trained_on": "train", "validation_metrics": row}, GOALS_FILE)

    cols = ["home_mae", "home_rmse", "away_mae", "away_rmse", "mean_poisson_deviance",
            "outcome_log_loss", "outcome_rps", "exact_score_hit_rate"]
    summary = pd.DataFrame({f: r for f, (_, _, r) in best.items()}).T[cols].astype(float)
    print("\nBest candidate per model family (validation 2024-25):")
    print(summary.round(4).to_string())
    print(f"\nSelected goals model: {winner} {json.dumps(params)} -> {GOALS_FILE}")


if __name__ == "__main__":
    main()
