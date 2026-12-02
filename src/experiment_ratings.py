"""Experiment: do time-decayed attack/defence ratings (src/team_ratings.py) improve the model?

Rolling averages treat every opponent alike: three goals against the champions count the same as
three against the bottom side. Dixon-Coles style ratings are fitted on all recent league matches
at once, so the strength of each opponent is taken into account.

Design, fixed before the first run:
  * Candidate: the current 36 features + dc_attack and dc_defence of both teams (40 features).
  * Same model and hyperparameter as now (Poisson regression, alpha from validation selection).
  * Fitted on the train seasons, judged once on validation 2024-25 (three leagues): adopted only
    if the outcome log loss is lower AND the 95% paired-bootstrap interval of the difference lies
    entirely below 0. The rating constants (decay 0.0019/day, ridge, window) are fixed, not tuned.
  * The test season is not used. The current season is reported afterwards, for information.

Usage:
    python -m src.experiment_ratings
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src import train_goals_model as tg
from src.data_loader import load_processed
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.final_evaluation import bootstrap_log_loss_diff
from src.team_ratings import compute_ratings
from src.train_classifier import REPORTS_DIR

RATING_COLS = ["home_dc_attack", "home_dc_defence", "away_dc_attack", "away_dc_defence"]


def with_ratings(features: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    r = compute_ratings(matches).set_index(["match_id", "is_home"])
    out = features.copy()
    for side, is_home in (("home", True), ("away", False)):
        part = r.xs(is_home, level="is_home")
        out[f"{side}_dc_attack"] = out["match_id"].map(part["dc_attack"])
        out[f"{side}_dc_defence"] = out["match_id"].map(part["dc_defence"])
    return out


def proba(fit, holdout, columns, alpha):
    models = {s: tg.make_poisson_regression(alpha).fit(fit[columns], fit[c]) for s, c in tg.TARGETS.items()}
    lam_h, lam_a = tg.predict_expected_goals(models, holdout[columns])
    return np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])


def compare(fit, holdout, alpha) -> dict:
    y = holdout["outcome"].map(CLASS_TO_INDEX).to_numpy()
    p_cur = proba(fit, holdout, FEATURE_COLUMNS, alpha)
    p_new = proba(fit, holdout, FEATURE_COLUMNS + RATING_COLS, alpha)
    d, lo, hi = bootstrap_log_loss_diff(y, p_new, p_cur)
    cur, new = classification_metrics(y, p_cur), classification_metrics(y, p_new)
    per_league = {lg: (classification_metrics(y[m], p_cur[m])["log_loss"], classification_metrics(y[m], p_new[m])["log_loss"])
                  for lg in holdout["League"].unique() for m in [(holdout["League"] == lg).to_numpy()]}
    return {"current": cur["log_loss"], "ratings": new["log_loss"], "acc_current": cur["accuracy"],
            "acc_ratings": new["accuracy"], "diff": d, "ci_low": lo, "ci_high": hi, "per_league": per_league}


def main() -> None:
    features = with_ratings(load_features(), load_processed())
    alpha = joblib.load(tg.GOALS_FILE)["params"]["alpha"]
    train, val = features[features["split"] == "train"], features[features["split"] == "validation"]
    print(f"Ratings missing in train: {train[RATING_COLS].isna().any(axis=1).mean():.1%} of matches "
          f"(filled with the median, as for other features)\n")
    r = compare(train, val, alpha)
    adopted = r["diff"] < 0 and r["ci_high"] < 0
    print(f"VALIDATION 2024-25 ({len(val)} matches), Poisson alpha={alpha}:")
    print(f"  current 36 features  log loss {r['current']:.4f}  accuracy {r['acc_current']:.1%}")
    print(f"  + team ratings       log loss {r['ratings']:.4f}  accuracy {r['acc_ratings']:.1%}")
    print(f"  difference {r['diff']:+.4f}  95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    for lg, (a, b) in r["per_league"].items():
        print(f"    {lg}: {a:.4f} -> {b:.4f}")
    print("\nDecision:", "ADOPT team ratings" if adopted else "keep the current features (no improvement with a 95% interval below 0)")

    live = features[features["split"] == "live"]
    rows = [{"split": "validation", **{k: v for k, v in r.items() if k != "per_league"}, "adopted": adopted}]
    if len(live):
        fit = features[features["split"].isin(["train", "validation"])]
        rl = compare(fit, live, alpha)
        print(f"\nFor information only - current season ({len(live)} matches): {rl['current']:.4f} -> {rl['ratings']:.4f}  "
              f"diff {rl['diff']:+.4f} [{rl['ci_low']:+.4f}, {rl['ci_high']:+.4f}]")
        rows.append({"split": "live (info)", **{k: v for k, v in rl.items() if k != "per_league"}})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "ratings_experiment.csv", index=False)


if __name__ == "__main__":
    main()
