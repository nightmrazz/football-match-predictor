"""Evaluation metrics for outcome probabilities and goal predictions.

Class order everywhere in this project: 0 = HOME_WIN, 1 = DRAW, 2 = AWAY_WIN.
This order is meaningful (home result from best to worst), which the RPS uses.

Conventions:
  * Brier score (multiclass): sum over the 3 classes of (p - y)^2, averaged over matches.
    Range 0 (perfect) .. 2 (certain and wrong). Uniform 1/3 guesses score 0.667.
  * Ranked Probability Score: mean over matches of 1/(K-1) * sum_k (CDF_pred_k - CDF_true_k)^2.
    Range 0 .. 1. Rewards putting probability near the true outcome (e.g. a draw is "closer" to
    a home win than an away win is).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    precision_recall_fscore_support,
)

CLASSES = ["HOME_WIN", "DRAW", "AWAY_WIN"]
CLASS_TO_INDEX = {c: i for i, c in enumerate(CLASSES)}


def check_probabilities(proba: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != len(CLASSES):
        raise ValueError(f"Expected shape (n, {len(CLASSES)}), got {proba.shape}")
    if (proba < -tol).any() or (proba > 1 + tol).any():
        raise ValueError("Probabilities must lie in [0, 1]")
    if not np.allclose(proba.sum(axis=1), 1.0, atol=tol):
        raise ValueError("Probabilities in each row must sum to 1")
    return proba


def one_hot(y: np.ndarray) -> np.ndarray:
    return np.eye(len(CLASSES))[np.asarray(y, dtype=int)]


def brier_score(y: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean(np.sum((check_probabilities(proba) - one_hot(y)) ** 2, axis=1)))


def ranked_probability_score(y: np.ndarray, proba: np.ndarray) -> float:
    cdf_pred = np.cumsum(check_probabilities(proba), axis=1)
    cdf_true = np.cumsum(one_hot(y), axis=1)
    return float(np.mean(np.sum((cdf_pred - cdf_true) ** 2, axis=1) / (len(CLASSES) - 1)))


def classification_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    proba = check_probabilities(proba)
    pred = proba.argmax(axis=1)
    _, _, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "log_loss": log_loss(y, proba, labels=[0, 1, 2]),
        "brier": brier_score(y, proba),
        "rps": ranked_probability_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": float(np.mean(f1)),
        "draws_predicted": int((pred == 1).sum()),
    }


def per_class_report(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    pred = check_probabilities(proba).argmax(axis=1)
    p, r, f1, support = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f1, "support": support}, index=CLASSES)


def confusion_table(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(y, check_probabilities(proba).argmax(axis=1), labels=[0, 1, 2])
    return pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])


def calibration_table(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """For each class: average predicted probability vs observed frequency, in equal-width bins."""
    proba = check_probabilities(proba)
    truth = one_hot(y)
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    for k, name in enumerate(CLASSES):
        bins = np.clip(np.digitize(proba[:, k], edges[1:-1]), 0, n_bins - 1)
        for b in np.unique(bins):
            mask = bins == b
            rows.append({"class": name, "bin": int(b), "n": int(mask.sum()),
                         "predicted": proba[mask, k].mean(), "observed": truth[mask, k].mean()})
    return pd.DataFrame(rows)


def goals_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.asarray(y_pred, dtype=float)
    if (y_pred <= 0).any():
        raise ValueError("Expected goals must be positive")
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "poisson_deviance": mean_poisson_deviance(y_true, y_pred),
    }
