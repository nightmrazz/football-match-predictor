"""Time-decayed attack / defence ratings (Dixon & Coles 1997 style), computed without leakage.

For every league and every calendar week, a weighted Poisson model is fitted on that league's
matches played BEFORE the week starts (Monday):

    log E[goals of team i against team j] = mu + home * [i at home] + attack_i - defence_j

Recent matches weigh more: weight = exp(-XI * age in days). XI = 0.0019 per day is the value
Dixon and Coles reported (0.0065 per half-week): a match a year old counts about half as much.
It is fixed in advance, not tuned. A small L2 penalty pulls teams with few matches towards the
league average. Matches older than WINDOW_YEARS are ignored (their weight is below 0.1).

Every match of a week gets the ratings fitted before that week, so its own result, and the
results of other matches in the same week, never enter its features. Ratings are per league:
a team's rating starts again when it moves to another league in the data.

Output, per team and match: dc_attack (higher = scores more) and dc_defence (higher = concedes
less), both relative to the league average.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

XI = 0.0019           # time decay per day (Dixon & Coles 1997)
RIDGE = 0.002         # L2 penalty: shrinks ratings of teams with little data towards 0
WINDOW_YEARS = 4
MIN_HISTORY = 150     # matches a league needs before ratings are fitted


def fit_ratings(history: pd.DataFrame, ref_date: pd.Timestamp) -> dict[str, tuple[float, float]]:
    """team -> (attack, defence) from matches before `ref_date`, with time-decay weights."""
    teams = sorted(set(history["HomeTeam"]) | set(history["AwayTeam"]))
    idx = {t: k for k, t in enumerate(teams)}
    n, m = len(history), len(teams)
    X = np.zeros((2 * n, 1 + 2 * m))
    home_i = history["HomeTeam"].map(idx).to_numpy()
    away_i = history["AwayTeam"].map(idx).to_numpy()
    rows = np.arange(n)
    X[rows, 0] = 1.0                                # home advantage
    X[rows, 1 + home_i] = 1.0                       # attack of the home team
    X[rows, 1 + m + away_i] = 1.0                   # defence of the away team (coefficient = weakness)
    X[n + rows, 1 + away_i] = 1.0
    X[n + rows, 1 + m + home_i] = 1.0
    y = np.concatenate([history["FTHG"].to_numpy(float), history["FTAG"].to_numpy(float)])
    age = (ref_date - history["Date"]).dt.days.to_numpy()
    w = np.tile(np.exp(-XI * age), 2)
    model = PoissonRegressor(alpha=RIDGE, max_iter=300).fit(X, y, sample_weight=w)
    att, weak = model.coef_[1:1 + m], model.coef_[1 + m:]
    att, weak = att - att.mean(), weak - weak.mean()
    return {t: (float(att[k]), float(-weak[k])) for t, k in idx.items()}


def compute_ratings(matches: pd.DataFrame) -> pd.DataFrame:
    """Pre-match ratings of both teams for every match: (match_id, is_home, dc_attack, dc_defence).

    Rows without a result (a future fixture) get ratings and are never used for fitting.
    """
    m = matches.sort_values(["Date", "match_id"])
    played = m[m["FTHG"].notna() & m["FTAG"].notna()]
    week = m["Date"] - pd.to_timedelta(m["Date"].dt.weekday, unit="D")
    rows = []
    for (league, start), group in m.groupby([m["League"], week], sort=True):
        hist = played[(played["League"] == league) & (played["Date"] < start)
                      & (played["Date"] >= start - pd.DateOffset(years=WINDOW_YEARS))]
        ratings = fit_ratings(hist, start) if len(hist) >= MIN_HISTORY else {}
        for r in group.itertuples(index=False):
            for team, is_home in ((r.HomeTeam, True), (r.AwayTeam, False)):
                att, dfn = ratings.get(team, (np.nan, np.nan))
                rows.append((r.match_id, is_home, att, dfn))
    return pd.DataFrame(rows, columns=["match_id", "is_home", "dc_attack", "dc_defence"])
