"""Train match-outcome classifiers on the train split and compare them on the validation split.

For each model family a few hyperparameter values are tried (deliberately few, to avoid
overfitting the validation season). The candidate with the lowest validation log loss
is kept per family, and the best family overall is saved as the main classifier.
The test split is NOT used here.

Usage:
    python -m src.train_classifier
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data_loader import PROJECT_ROOT
from src.evaluate import CLASS_TO_INDEX, CLASSES, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.preprocessing import get_split

SEED = 42
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CLASSIFIER_FILE = MODELS_DIR / "classifier.joblib"


def get_xy(features: pd.DataFrame, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = get_split(features, split)
    return df[FEATURE_COLUMNS], df["outcome"].map(CLASS_TO_INDEX).to_numpy()


# Every model sees missing values (teams with no history) only through a pipeline step that is
# fitted on the training data, so validation/test statistics never leak into preprocessing.
def make_logistic_regression(C: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000))


def make_random_forest(min_samples_leaf: int):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=500, min_samples_leaf=min_samples_leaf,
                                                random_state=SEED, n_jobs=-1))


def make_xgboost(max_depth: int):
    # XGBoost handles missing values natively, so no imputer is needed.
    return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=max_depth, subsample=0.8,
                         colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
                         random_state=SEED, n_jobs=-1)


CANDIDATES = {
    "baseline_majority": [({"strategy": "most_frequent"}, lambda: DummyClassifier(strategy="most_frequent"))],
    "baseline_frequencies": [({"strategy": "prior"}, lambda: DummyClassifier(strategy="prior"))],
    "logistic_regression": [({"C": C}, lambda C=C: make_logistic_regression(C)) for C in (0.01, 0.1, 1.0)],
    "random_forest": [({"min_samples_leaf": n}, lambda n=n: make_random_forest(n)) for n in (20, 50, 100)],
    "xgboost": [({"max_depth": d}, lambda d=d: make_xgboost(d)) for d in (2, 3, 4)],
}


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Class probabilities in the project's class order, guaranteed to sum to 1."""
    proba = np.zeros((len(X), len(CLASSES)))
    proba[:, model.classes_] = model.predict_proba(X)
    return proba / proba.sum(axis=1, keepdims=True)


def train_and_compare(features: pd.DataFrame):
    X_train, y_train = get_xy(features, "train")
    X_val, y_val = get_xy(features, "validation")

    rows, best = [], {}
    for family, candidates in CANDIDATES.items():
        for params, build in candidates:
            model = build().fit(X_train, y_train)
            metrics = classification_metrics(y_val, predict_proba(model, X_val))
            rows.append({"model": family, "params": json.dumps(params), **metrics})
            if family not in best or metrics["log_loss"] < best[family][2]["log_loss"]:
                best[family] = (model, params, metrics)
            print(f"  {family:22s} {json.dumps(params):28s} val log loss {metrics['log_loss']:.4f}")
    return pd.DataFrame(rows), best


def save_artifact(path: Path, model, family: str, params: dict, val_metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "family": family, "params": params, "classes": CLASSES,
                 "feature_columns": FEATURE_COLUMNS, "trained_on": "train", "validation_metrics": val_metrics}, path)


def load_artifact(path: Path = CLASSIFIER_FILE) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.train_classifier` first.")
    artifact = joblib.load(path)
    if artifact["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Model was trained with different features; retrain it.")
    return artifact


def main() -> None:
    features = load_features()
    print("Training on train split, evaluating on validation split (test split untouched)\n")
    results, best = train_and_compare(features)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "classifier_validation.csv", index=False)

    for family, (model, params, metrics) in best.items():
        save_artifact(MODELS_DIR / f"classifier_{family}.joblib", model, family, params, metrics)
    learned = {f: v for f, v in best.items() if not f.startswith("baseline")}
    winner = min(learned, key=lambda f: learned[f][2]["log_loss"])
    model, params, metrics = learned[winner]
    save_artifact(CLASSIFIER_FILE, model, winner, params, metrics)

    summary = pd.DataFrame({f: {"params": json.dumps(p), **m} for f, (_, p, m) in best.items()}).T
    print("\nBest candidate per model family (validation 2024-25):")
    print(summary.drop(columns="params").astype(float).round(4).to_string())
    print(f"\nSelected classifier: {winner} {json.dumps(learned[winner][1])} -> {CLASSIFIER_FILE}")


if __name__ == "__main__":
    main()
