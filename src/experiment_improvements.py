"""Experiment: tuned Elo, a season-progress feature and a Dixon-Coles correction.

Motivation: against the betting market the model loses most at the start of a season
(Aug-Sep log-loss gap 0.035 vs 0.014 for the rest), and the independent Poisson score matrix is
known to underestimate low-scoring draws.

Candidates
  A. elo_tuned     Elo K / home advantage / season carry-over chosen by grid search
                   (the current values 20 / 65 / 0.8 were fixed by convention, never tuned)
  B. season_games  + number of league matches each team has played this season (0 at the start),
                   so the model can tell how much of the form window is from the current season
  C. dixon_coles   the Dixon-Coles (1997) adjustment of the 0-0, 1-0, 0-1 and 1-1 cells of the
                   score matrix with one parameter rho (rho < 0 means more 0-0 and 1-1)

Design, fixed before the first run:
  * Tuning (Elo grid, rho) uses ONLY the train seasons: models are fitted on 2015-16..2021-22 and
    scored on 2022-23..2023-24 (the "inner" hold-out). The validation season is not looked at.
  * Each candidate is then judged once on the VALIDATION season (2024-25), models fitted on all
    train seasons, against the current model: adopted only if the log loss is lower AND the 95%
    paired-bootstrap interval of the difference lies entirely below 0 (the rule used for Elo).
  * Candidates are applied in order A, B, C, each on top of whatever was adopted before it.
  * The test season is not used. The current season is reported afterwards, for information.

Usage:
    python -m src.experiment_improvements
"""

from __future__ import annotations

import itertools

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from src import train_goals_model as tg
from src.data_loader import load_processed
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.feature_engineering import (ELO_CARRY, ELO_HOME, ELO_K, FEATURE_COLUMNS, compute_elo,
                                     load_features)
from src.final_evaluation import bootstrap_log_loss_diff
from src.preprocessing import TRAIN_SEASONS
from src.train_classifier import REPORTS_DIR

INNER_FIT, INNER_HOLDOUT = TRAIN_SEASONS[:-2], TRAIN_SEASONS[-2:]
ELO_GRID = {"k": [10, 15, 20, 25, 30, 40], "home_advantage": [40, 55, 65, 80, 95], "carry": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}
SEASON_GAMES = ["home_season_games", "away_season_games"]
EARLY_MONTHS = (8, 9)


# --------------------------------------------------------------------------- Dixon-Coles


def dixon_coles_matrix(lam_h: float, lam_a: float, rho: float, max_goals: int = tg.MAX_GOALS) -> np.ndarray:
    """Independent Poisson score matrix with the Dixon-Coles low-score adjustment, renormalised."""
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
    m[0, 0] *= 1 - lam_h * lam_a * rho
    m[0, 1] *= 1 + lam_h * rho
    m[1, 0] *= 1 + lam_a * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


def fit_rho(lam_h, lam_a, home_goals, away_goals) -> float:
    """Maximum-likelihood rho for exact scores, with the expected goals held fixed."""
    hg, ag = np.asarray(home_goals), np.asarray(away_goals)
    lam_h, lam_a = np.asarray(lam_h), np.asarray(lam_a)

    def nll(rho):
        tau = np.ones_like(lam_h)
        tau = np.where((hg == 0) & (ag == 0), 1 - lam_h * lam_a * rho, tau)
        tau = np.where((hg == 0) & (ag == 1), 1 + lam_h * rho, tau)
        tau = np.where((hg == 1) & (ag == 0), 1 + lam_a * rho, tau)
        tau = np.where((hg == 1) & (ag == 1), 1 - rho, tau)
        if (tau <= 0).any():
            return np.inf
        # Renormalisation constant of each matrix (tiny, but keeps the likelihood exact).
        z = 1 + rho * (-lam_h * lam_a * np.exp(-lam_h - lam_a) + lam_h * np.exp(-lam_h - lam_a) * lam_a
                       + lam_a * np.exp(-lam_h - lam_a) * lam_h - lam_h * lam_a * np.exp(-lam_h - lam_a))
        return -(np.log(tau) - np.log(z)).sum()

    return float(minimize_scalar(nll, bounds=(-0.3, 0.3), method="bounded").x)


# --------------------------------------------------------------------------- helpers


def with_elo(features: pd.DataFrame, matches: pd.DataFrame, **params) -> pd.DataFrame:
    elo = compute_elo(matches, **params).set_index(["match_id", "is_home"])["elo"]
    out = features.copy()
    out["home_elo"] = out["match_id"].map(elo.xs(True, level="is_home"))
    out["away_elo"] = out["match_id"].map(elo.xs(False, level="is_home"))
    return out


def season_games(matches: pd.DataFrame) -> pd.DataFrame:
    """Number of earlier league matches each side has played in the same season."""
    m = matches.sort_values(["Date", "match_id"])
    long = pd.concat([m.assign(team=m["HomeTeam"], is_home=True), m.assign(team=m["AwayTeam"], is_home=False)])
    long = long.sort_values(["Date", "match_id", "is_home"], ascending=[True, True, False])
    long["season_games"] = long.groupby(["League", "Season", "team"]).cumcount()
    s = long.set_index(["match_id", "is_home"])["season_games"]
    return pd.DataFrame({"match_id": m["match_id"],
                         "home_season_games": m["match_id"].map(s.xs(True, level="is_home")),
                         "away_season_games": m["match_id"].map(s.xs(False, level="is_home"))})


def expected_goals(fit: pd.DataFrame, holdout: pd.DataFrame, columns: list[str], alpha: float):
    models = {s: tg.make_poisson_regression(alpha).fit(fit[columns], fit[c]) for s, c in tg.TARGETS.items()}
    return tg.predict_expected_goals(models, holdout[columns])


def outcome_proba(lam_h, lam_a, rho: float = 0.0) -> np.ndarray:
    return np.array([tg.outcome_probabilities(dixon_coles_matrix(h, a, rho)) for h, a in zip(lam_h, lam_a)])


def y_of(df: pd.DataFrame) -> np.ndarray:
    return df["outcome"].map(CLASS_TO_INDEX).to_numpy()


def log_loss_of(df, proba) -> float:
    return classification_metrics(y_of(df), proba)["log_loss"]


def early(df: pd.DataFrame) -> np.ndarray:
    return df["Date"].dt.month.isin(EARLY_MONTHS).to_numpy()


def judge(name, holdout, proba_new, proba_cur) -> dict:
    y = y_of(holdout)
    d, lo, hi = bootstrap_log_loss_diff(y, proba_new, proba_cur)
    e = early(holdout)
    row = {"candidate": name, "log_loss_current": log_loss_of(holdout, proba_cur),
           "log_loss_candidate": log_loss_of(holdout, proba_new), "diff": d, "ci_low": lo, "ci_high": hi,
           "early_diff": log_loss_of(holdout[e], proba_new[e]) - log_loss_of(holdout[e], proba_cur[e]),
           "adopted": bool(d < 0 and hi < 0)}
    print(f"  {name:13s} current {row['log_loss_current']:.4f} -> {row['log_loss_candidate']:.4f}   "
          f"diff {d:+.4f} [{lo:+.4f}, {hi:+.4f}]   Aug-Sep diff {row['early_diff']:+.4f}   "
          f"-> {'ADOPT' if row['adopted'] else 'reject'}")
    return row


# --------------------------------------------------------------------------- main


def main() -> None:
    matches = load_processed()
    alpha = joblib.load(tg.GOALS_FILE)["params"]["alpha"]
    features = load_features().merge(season_games(matches), on="match_id")
    inner_fit = features[features["Season"].isin(INNER_FIT)]
    inner_hold = features[features["Season"].isin(INNER_HOLDOUT)]
    train, val = features[features["split"] == "train"], features[features["split"] == "validation"]
    print(f"Tuning: fit {INNER_FIT[0]}..{INNER_FIT[-1]}, score {INNER_HOLDOUT}; decision on validation 2024-25 "
          f"(Poisson regression alpha={alpha})\n")

    # ---- A. Elo grid search on the inner hold-out
    grid = []
    for k, h, c in itertools.product(*ELO_GRID.values()):
        f = with_elo(features, matches, k=k, home_advantage=h, carry=c)
        fi, ho = f.loc[inner_fit.index], f.loc[inner_hold.index]
        grid.append({"k": k, "home_advantage": h, "carry": c,
                     "inner_log_loss": log_loss_of(ho, outcome_proba(*expected_goals(fi, ho, FEATURE_COLUMNS, alpha)))})
    grid = pd.DataFrame(grid).sort_values("inner_log_loss")
    grid.to_csv(REPORTS_DIR / "elo_grid.csv", index=False)
    best = grid.iloc[0]
    current = grid[(grid["k"] == ELO_K) & (grid["home_advantage"] == ELO_HOME) & (grid["carry"] == ELO_CARRY)].iloc[0]
    params = {"k": float(best["k"]), "home_advantage": float(best["home_advantage"]), "carry": float(best["carry"])}
    print(f"A. Elo grid ({len(grid)} combinations), inner hold-out log loss:")
    print(f"   current K={ELO_K:g}, home={ELO_HOME:g}, carry={ELO_CARRY:g}: {current['inner_log_loss']:.4f}")
    print(f"   best    K={params['k']:g}, home={params['home_advantage']:g}, carry={params['carry']:g}: "
          f"{best['inner_log_loss']:.4f}\n")

    rows = []
    columns = list(FEATURE_COLUMNS)
    base = features
    print("Decision on validation 2024-25:")
    lam_cur = expected_goals(train, val, columns, alpha)
    p_cur = outcome_proba(*lam_cur)

    tuned = with_elo(features, matches, **params)
    lam_new = expected_goals(tuned.loc[train.index], tuned.loc[val.index], columns, alpha)
    rows.append(judge("elo_tuned", val, outcome_proba(*lam_new), p_cur))
    if rows[-1]["adopted"]:
        base, lam_cur, p_cur = tuned, lam_new, outcome_proba(*lam_new)

    # ---- B. season progress
    cols_b = columns + SEASON_GAMES
    lam_new = expected_goals(base.loc[train.index], base.loc[val.index], cols_b, alpha)
    rows.append(judge("season_games", val, outcome_proba(*lam_new), p_cur))
    if rows[-1]["adopted"]:
        columns, lam_cur, p_cur = cols_b, lam_new, outcome_proba(*lam_new)

    # ---- C. Dixon-Coles: rho from the inner hold-out only
    fi, ho = base.loc[inner_fit.index], base.loc[inner_hold.index]
    rho = fit_rho(*expected_goals(fi, ho, columns, alpha), ho["home_goals"], ho["away_goals"])
    rows.append({**judge("dixon_coles", val, outcome_proba(*lam_cur, rho), p_cur), "rho": rho})
    print(f"     (rho = {rho:+.4f}, fitted on the inner hold-out)")
    adopted_rho = rho if rows[-1]["adopted"] else 0.0

    pd.DataFrame(rows).to_csv(REPORTS_DIR / "improvement_experiment.csv", index=False)
    adopted = [r["candidate"] for r in rows if r["adopted"]]
    print("\nAdopted:", ", ".join(adopted) if adopted else "nothing (current model stays)")

    # ---- for information: draws and the current season
    y = y_of(val)
    print(f"\nValidation draws: actual {np.mean(y == 1):.1%}, predicted mean "
          f"{outcome_proba(*lam_cur)[:, 1].mean():.1%} (independent) vs {outcome_proba(*lam_cur, rho)[:, 1].mean():.1%} (Dixon-Coles)")
    live_idx = features.index[features["split"] == "live"]
    if len(live_idx):
        fit_idx = features.index[features["split"].isin(["train", "validation"])]
        p_old = outcome_proba(*expected_goals(features.loc[fit_idx], features.loc[live_idx], list(FEATURE_COLUMNS), alpha))
        p_new = outcome_proba(*expected_goals(base.loc[fit_idx], base.loc[live_idx], columns, alpha), adopted_rho)
        live = features.loc[live_idx]
        d, lo, hi = bootstrap_log_loss_diff(y_of(live), p_new, p_old)
        print(f"For information only, current season ({len(live)} matches): "
              f"{log_loss_of(live, p_old):.4f} -> {log_loss_of(live, p_new):.4f}  diff {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
