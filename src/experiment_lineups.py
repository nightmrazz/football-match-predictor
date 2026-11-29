"""Experiment: do starting line-ups add information beyond Elo, form and shots? (StatsBomb 2015/16)

Line-up features are relative to each team's own recent matches, so they describe *who is
missing*, not *who the players are*, and the same relationship could apply in any season:
    absent_xg_share       share of the team's non-penalty xG in its previous 10 matches produced
                          by players who are not in today's starting XI
    absent_minutes_share  share of the team's minutes in its previous 10 matches played by them
    gk_changed            1 if today's goalkeeper is not the one who started most of those matches
Real (StatsBomb) xG form is tested separately: xG for / against per match over the previous 5.
Everything comes from earlier matches plus today's starting XI, which is announced about an
hour before kickoff, so nothing from the match itself is used.

Design, fixed before the first run:
  * Base prediction: the project's current Poisson goals model (feature set elo_xg, alpha 0.1),
    fitted on the train + validation seasons EXCLUDING 2015/16, then applied to 2015/16.
  * Eligible matches: both teams have at least 5 earlier StatsBomb matches that season.
  * First half of eligible matches (by date) trains small per-side Poisson "adjustment" models,
    the second half tests them:
        recalibrated    log(base expected goals) only
        lineups         + line-up features of both teams
        real_xg         + real xG form of both teams
        lineups_real_xg + both
  * Rule: a variant adds value only if its test log loss beats "recalibrated" AND the 95%
    paired-bootstrap interval of the difference lies entirely below 0.

Usage:
    python -m src.statsbomb          # once, downloads the data
    python -m src.experiment_lineups
"""

from __future__ import annotations

import difflib

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import train_goals_model as tg
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.final_evaluation import bootstrap_log_loss_diff
from src.statsbomb import OUT_DIR, SEASON
from src.train_classifier import REPORTS_DIR

HISTORY = 10        # previous matches used to define a team's usual players
XG_WINDOW = 5
MIN_HISTORY = 5     # matches a team needs before its line-up features count
ADJUST_ALPHA = 0.01
LINEUP_COLS = ["absent_xg_share", "absent_minutes_share", "gk_changed"]
REAL_XG_COLS = ["sb_xg_for_5", "sb_xg_against_5"]
VARIANTS = {
    "recalibrated": [],
    "lineups": LINEUP_COLS,
    "real_xg": REAL_XG_COLS,
    "lineups_real_xg": LINEUP_COLS + REAL_XG_COLS,
}


def team_match_features(matches: pd.DataFrame, lineups: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match: line-up and real-xG features built from earlier matches only."""
    npxg = (shots[~shots["penalty"]].groupby(["match_id", "team", "player_id"])["xg"].sum()
            .rename("npxg").reset_index())
    players = lineups.merge(npxg, on=["match_id", "team", "player_id"], how="left").fillna({"npxg": 0.0})
    team_xg = shots.groupby(["match_id", "team"])["xg"].sum()

    sides = []
    for side, opp in [("home", "away"), ("away", "home")]:
        sides.append(matches[["match_id", "Date", f"{side}_team", f"{opp}_team"]]
                     .set_axis(["match_id", "Date", "team", "opponent"], axis=1))
    team_matches = pd.concat(sides).sort_values(["Date", "match_id"]).reset_index(drop=True)
    team_matches["xg_for"] = [team_xg.get((m, t), 0.0) for m, t in zip(team_matches["match_id"], team_matches["team"])]
    team_matches["xg_against"] = [team_xg.get((m, o), 0.0) for m, o in zip(team_matches["match_id"], team_matches["opponent"])]

    rows = []
    for team, tm in team_matches.groupby("team", sort=False):
        ids = tm["match_id"].tolist()
        for k, match_id in enumerate(ids):
            row = {"match_id": match_id, "team": team, "history": min(k, HISTORY)}
            prev_xg = tm.iloc[max(0, k - XG_WINDOW):k]
            row["sb_xg_for_5"] = prev_xg["xg_for"].mean() if k else np.nan
            row["sb_xg_against_5"] = prev_xg["xg_against"].mean() if k else np.nan
            if k >= MIN_HISTORY:
                prev_ids = ids[k - HISTORY if k > HISTORY else 0:k]
                hist = players[(players["team"] == team) & players["match_id"].isin(prev_ids)]
                today = players[(players["team"] == team) & (players["match_id"] == match_id)]
                starters = set(today.loc[today["starter"], "player_id"])
                absent = ~hist["player_id"].isin(starters)
                total_xg, total_min = hist["npxg"].sum(), hist["minutes"].sum()
                row["absent_xg_share"] = hist.loc[absent, "npxg"].sum() / total_xg if total_xg > 0 else 0.0
                row["absent_minutes_share"] = hist.loc[absent, "minutes"].sum() / total_min if total_min > 0 else 0.0
                usual_gk = hist.loc[hist["goalkeeper"], "player_id"].mode()
                today_gk = set(today.loc[today["goalkeeper"], "player_id"])
                row["gk_changed"] = float(len(usual_gk) > 0 and usual_gk.iloc[0] not in today_gk)
            rows.append(row)
    return pd.DataFrame(rows)


def _norm(name: str) -> str:
    for word in ["FC", "CF", "AFC", "Club", "de", "Real", "Deportivo", "RCD", "UD", "SD", "CD", "RC", "Hotspur", "Albion"]:
        name = name.replace(word, " ")
    return " ".join(name.lower().split())


def map_to_project(sb: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """Attach our match_id to each StatsBomb match by league, date and score, then team-name similarity."""
    out = []
    for m in sb.itertuples():
        cand = ours[(ours["League"] == m.League) & (ours["Date"] == pd.Timestamp(m.Date))
                    & (ours["home_goals"] == m.home_score) & (ours["away_goals"] == m.away_score)]
        if cand.empty:
            continue
        sim = [difflib.SequenceMatcher(None, _norm(m.home_team), _norm(h)).ratio()
               + difflib.SequenceMatcher(None, _norm(m.away_team), _norm(a)).ratio()
               for h, a in zip(cand["HomeTeam"], cand["AwayTeam"])]
        best = cand.iloc[int(np.argmax(sim))]
        out.append({"sb_match_id": m.match_id, "match_id": best["match_id"], "name_match": max(sim) / 2})
    return pd.DataFrame(out)


def _side_frame(df: pd.DataFrame, side: str, cols: list[str]) -> pd.DataFrame:
    opp = "away" if side == "home" else "home"
    X = pd.DataFrame({"log_base": np.log(df[f"base_{side}"])}, index=df.index)
    for c in cols:
        X[f"own_{c}"] = df[f"{side}_{c}"]
        X[f"opp_{c}"] = df[f"{opp}_{c}"]
    return X


def run_variants(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    y_test = test["outcome"].map(CLASS_TO_INDEX).to_numpy()
    probas, rows = {}, {}

    base_p = np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(test["base_home"], test["base_away"])])
    probas["base_unadjusted"] = base_p
    for name, cols in VARIANTS.items():
        lam = {}
        for side in ("home", "away"):
            model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=ADJUST_ALPHA, max_iter=1000))
            model.fit(_side_frame(train, side, cols), train[f"{side}_goals"])
            lam[side] = model.predict(_side_frame(test, side, cols))
        probas[name] = np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam["home"], lam["away"])])
    for name, p in probas.items():
        m = classification_metrics(y_test, p)
        rows[name] = {"log_loss": m["log_loss"], "rps": m["rps"], "accuracy": m["accuracy"]}
        if name not in ("recalibrated", "base_unadjusted"):
            d, lo, hi = bootstrap_log_loss_diff(y_test, p, probas["recalibrated"])
            rows[name].update({"diff_vs_recalibrated": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).T, probas


def main() -> None:
    sb = pd.read_csv(OUT_DIR / "matches.csv")
    lineups = pd.read_csv(OUT_DIR / "lineups.csv")
    shots = pd.read_csv(OUT_DIR / "shots.csv")
    features = load_features()

    # Base model trained without 2015/16, so its predictions for 2015/16 are out-of-sample.
    fit = features[features["split"].isin(["train", "validation"]) & (features["Season"] != SEASON)]
    target = features[features["Season"] == SEASON].copy()
    for side, col in tg.TARGETS.items():
        model = tg.make_poisson_regression(alpha=0.1).fit(fit[FEATURE_COLUMNS], fit[col])
        target[f"base_{side}"] = model.predict(target[FEATURE_COLUMNS])

    mapping = map_to_project(sb, target)
    print(f"Matched {len(mapping)}/{len(sb)} StatsBomb matches to the project's data "
          f"(lowest team-name similarity {mapping['name_match'].min():.2f})")

    tf = team_match_features(sb, lineups, shots)
    df = sb.merge(mapping, left_on="match_id", right_on="sb_match_id", suffixes=("_sb", ""))
    for side in ("home", "away"):
        side_tf = tf.rename(columns={c: f"{side}_{c}" for c in tf.columns if c not in ("match_id", "team")})
        df = df.merge(side_tf, left_on=["match_id_sb", f"{side}_team"], right_on=["match_id", "team"],
                      suffixes=("", "_drop")).drop(columns=["match_id_drop", "team"])
    df = df.merge(target[["match_id", "outcome", "home_goals", "away_goals", "base_home", "base_away"]], on="match_id")

    eligible = df[(df["home_history"] >= MIN_HISTORY) & (df["away_history"] >= MIN_HISTORY)].sort_values(["Date", "match_id"])
    half = len(eligible) // 2
    train, test = eligible.iloc[:half], eligible.iloc[half:]
    print(f"Eligible matches: {len(eligible)}; train {len(train)} ({train['Date'].min()}..{train['Date'].max()}), "
          f"test {len(test)} ({test['Date'].min()}..{test['Date'].max()})\n")

    desc = eligible[[f"home_{c}" for c in LINEUP_COLS]].describe().T[["mean", "50%", "max"]]
    print("Line-up features (home side), eligible matches:")
    print(desc.round(3).to_string(), "\n")

    results, _ = run_variants(train, test)
    results = results.astype(float)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "lineup_experiment.csv")
    print("Test half of 2015/16 (outcome probabilities from the score matrix):")
    print(results.round(4).to_string())

    passed = results.index[results["ci_high"] < 0].tolist()
    print("\nDecision:", f"{', '.join(passed)} add value (95% interval below 0)" if passed
          else "no variant beat the recalibrated base with a 95% interval below 0")


if __name__ == "__main__":
    main()
