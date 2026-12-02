"""Experiment: does training on five leagues instead of two improve Premier League / La Liga predictions?

More matches give the model's coefficients (how much form, Elo or xG matter) more data. The
predictions are still only for E0 and SP1: the extra leagues are used for fitting, never scored.

Extra leagues (football-data.co.uk, same columns): Bundesliga (D1), Serie A (I1), Ligue 1 (F1).
They are downloaded to data/external/football-data/ (git-ignored, not redistributed). Features are
built by the project's own code on all five leagues together. Elo is per league and rolling
statistics are per team, so the E0/SP1 rows are identical to the current features; the script
checks this before anything else.

Variants
  two_leagues        current model: fitted on E0 + SP1
  five_leagues       fitted on all five leagues
  five_leagues_ids   same + one indicator column per league (leagues differ in goals per game)

Design, fixed before the first run:
  * The two five-league variants are compared on the train seasons only: fitted on
    2015-16..2021-22, scored on E0 + SP1 in 2022-23..2023-24. The better one goes forward.
  * That variant is judged once on validation 2024-25 (E0 + SP1, fitted on all train seasons)
    against two_leagues: adopted only if the log loss is lower AND the 95% paired-bootstrap
    interval of the difference lies entirely below 0.
  * The test season is not used. The current season is reported afterwards, for information.

Usage:
    python -m src.experiment_leagues
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src import train_goals_model as tg
from src.data_loader import (PROJECT_ROOT, SEASONS, download_season, load_processed, load_raw_season,
                             raw_path, sort_chronologically, validate_matches)
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, build_features, fit_shot_xg, load_features
from src.final_evaluation import bootstrap_log_loss_diff
from src.preprocessing import TRAIN_SEASONS
from src.train_classifier import REPORTS_DIR

EXTRA_LEAGUES = {"D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}
EXTRA_DIR = PROJECT_ROOT / "data" / "external" / "football-data"
TARGET_LEAGUES = ["E0", "SP1"]
ALL_LEAGUES = TARGET_LEAGUES + list(EXTRA_LEAGUES)
INNER_FIT, INNER_HOLDOUT = TRAIN_SEASONS[:-2], TRAIN_SEASONS[-2:]
EXTRA_MATCH_ID_OFFSET = 1_000_000
LEAGUE_IDS = [f"league_{lg}" for lg in ALL_LEAGUES]


def load_extra_matches(seasons: list[str] = SEASONS) -> pd.DataFrame:
    frames = []
    for league in EXTRA_LEAGUES:
        for season in seasons:
            download_season(league, season, EXTRA_DIR)
            frames.append(load_raw_season(raw_path(league, season, EXTRA_DIR), league, season))
    df = sort_chronologically(pd.concat(frames, ignore_index=True))
    validate_matches(df, expected_per_season=None)  # 18-team leagues and the cut-short Ligue 1 2019-20
    df.insert(0, "match_id", range(EXTRA_MATCH_ID_OFFSET, EXTRA_MATCH_ID_OFFSET + len(df)))
    return df


def check_team_names_unique(matches: pd.DataFrame) -> None:
    """Rolling statistics group by team name, so a name shared by two leagues would mix their histories."""
    long = pd.concat([matches[["League", "HomeTeam"]].set_axis(["League", "team"], axis=1),
                      matches[["League", "AwayTeam"]].set_axis(["League", "team"], axis=1)]).drop_duplicates()
    shared = long[long["team"].duplicated(keep=False)]
    if len(shared):
        raise ValueError(f"Team names in more than one league: {sorted(shared['team'].unique())}")


def with_league_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for lg, col in zip(ALL_LEAGUES, LEAGUE_IDS):
        out[col] = (out["League"] == lg).astype(float)
    return out


def proba(fit: pd.DataFrame, holdout: pd.DataFrame, columns: list[str], alpha: float) -> np.ndarray:
    models = {s: tg.make_poisson_regression(alpha).fit(fit[columns], fit[c]) for s, c in tg.TARGETS.items()}
    lam_h, lam_a = tg.predict_expected_goals(models, holdout[columns])
    return np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])


def y_of(df: pd.DataFrame) -> np.ndarray:
    return df["outcome"].map(CLASS_TO_INDEX).to_numpy()


def log_loss_of(df: pd.DataFrame, p: np.ndarray) -> float:
    return classification_metrics(y_of(df), p)["log_loss"]


def main() -> None:
    ours = load_processed()
    ours = ours[ours["League"].isin(TARGET_LEAGUES)]  # Serie A is now a project league; here it stays "extra"
    extra = load_extra_matches()
    combined = pd.concat([ours, extra], ignore_index=True)
    check_team_names_unique(combined)
    print(f"Matches: {len(ours):,} in E0/SP1 + {len(extra):,} in {', '.join(EXTRA_LEAGUES.values())}")
    print(extra.groupby("League").size().to_string(), "\n")

    feats = with_league_ids(build_features(combined, fit_shot_xg(ours)))  # same xG coefficients as now
    current = load_features()
    current = current[current["League"].isin(TARGET_LEAGUES)]
    mine = feats[feats["League"].isin(TARGET_LEAGUES)].set_index("match_id").loc[current["match_id"]]
    np.testing.assert_allclose(mine[FEATURE_COLUMNS].to_numpy(float), current[FEATURE_COLUMNS].to_numpy(float),
                               rtol=1e-9, equal_nan=True)
    print("Check passed: E0/SP1 features are identical to the current ones.\n")

    alpha = joblib.load(tg.GOALS_FILE)["params"]["alpha"]
    cols = list(FEATURE_COLUMNS)
    target = feats["League"].isin(TARGET_LEAGUES)
    season = feats["Season"]
    variants = {"two_leagues": (target, cols), "five_leagues": (slice(None), cols),
                "five_leagues_ids": (slice(None), cols + LEAGUE_IDS)}

    def fit_rows(variant, seasons):
        rows, _ = variants[variant]
        f = feats[rows] if not isinstance(rows, slice) else feats
        return f[f["Season"].isin(seasons)]

    # ---- choose between the five-league variants on the train seasons only
    inner = feats[target & season.isin(INNER_HOLDOUT)]
    print(f"Inner hold-out (E0+SP1 {INNER_HOLDOUT}, {len(inner)} matches), fitted on {INNER_FIT[0]}..{INNER_FIT[-1]}:")
    inner_ll = {}
    for name, (_, c) in variants.items():
        inner_ll[name] = log_loss_of(inner, proba(fit_rows(name, INNER_FIT), inner, c, alpha))
        print(f"  {name:17s} {inner_ll[name]:.4f}")
    chosen = min(["five_leagues", "five_leagues_ids"], key=inner_ll.get)
    print(f"  -> goes forward: {chosen}\n")

    # ---- one decision on validation
    val = feats[target & (feats["split"] == "validation")]
    p_cur = proba(fit_rows("two_leagues", TRAIN_SEASONS), val, cols, alpha)
    p_new = proba(fit_rows(chosen, TRAIN_SEASONS), val, variants[chosen][1], alpha)
    d, lo, hi = bootstrap_log_loss_diff(y_of(val), p_new, p_cur)
    adopted = bool(d < 0 and hi < 0)
    print(f"Validation 2024-25 ({len(val)} matches): two_leagues {log_loss_of(val, p_cur):.4f} -> "
          f"{chosen} {log_loss_of(val, p_new):.4f}   diff {d:+.4f} [{lo:+.4f}, {hi:+.4f}]   "
          f"-> {'ADOPT' if adopted else 'reject'}")
    rows = [{"stage": "inner", "variant": k, "log_loss": v} for k, v in inner_ll.items()]
    rows.append({"stage": "validation", "variant": chosen, "log_loss": log_loss_of(val, p_new),
                 "baseline_log_loss": log_loss_of(val, p_cur), "diff": d, "ci_low": lo, "ci_high": hi,
                 "adopted": adopted})
    for lg in TARGET_LEAGUES:
        m = (val["League"] == lg).to_numpy()
        print(f"  {lg}: {log_loss_of(val[m], p_cur[m]):.4f} -> {log_loss_of(val[m], p_new[m]):.4f}")

    # ---- for information: current season
    live = feats[target & (feats["split"] == "live")]
    if len(live):
        fit_seasons = TRAIN_SEASONS + ["2425"]
        p_old = proba(fit_rows("two_leagues", fit_seasons), live, cols, alpha)
        p_alt = proba(fit_rows(chosen, fit_seasons), live, variants[chosen][1], alpha)
        d2, lo2, hi2 = bootstrap_log_loss_diff(y_of(live), p_alt, p_old)
        print(f"\nFor information only, current season ({len(live)} matches, fitted on train+validation): "
              f"{log_loss_of(live, p_old):.4f} -> {log_loss_of(live, p_alt):.4f}  diff {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]")
        rows.append({"stage": "live (info)", "variant": chosen, "log_loss": log_loss_of(live, p_alt),
                     "baseline_log_loss": log_loss_of(live, p_old), "diff": d2, "ci_low": lo2, "ci_high": hi2})
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "league_experiment.csv", index=False)


if __name__ == "__main__":
    main()
