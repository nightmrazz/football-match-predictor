"""Experiment: do team news and line-ups (API-Football, 2022/23-2024/25) improve the predictions?

The earlier StatsBomb test used one old season (2015/16, 330 test matches). API-Football's free
plan gives three recent seasons of both leagues, including the validation season, with
  * injuries:  players listed as missing for each fixture (known days before the match)
  * line-ups:  starting XI (announced about an hour before kickoff)

Features per team and match, from that team's previous matches in the API data plus today's news:
    injured_regulars    players listed as missing today who started at least 5 of the team's
                        previous 10 league matches
    absent_start_share  share of the starts in the previous 10 matches made by players who are not
                        in today's starting XI (0 = the usual XI, 0.3 = three or four changes)
    gk_changed          1 if today's goalkeeper is not the one who started most of those matches
A team needs at least 5 previous matches in the API data for its features to count.

Design, fixed before the first run:
  * Base prediction: the project's Poisson goals model (feature set elo_xg, alpha 0.1), refitted
    for each season on all earlier seasons only, so every base prediction is out-of-sample.
  * Small per-side Poisson "adjustment" models on log(base expected goals) + both teams' features
    are fitted on 2022/23 + 2023/24 and tested once on 2024/25 (the project's validation season).
        recalibrated     log(base) only (the reference)
        injuries         + injured_regulars          (information available days before)
        lineups          + absent_start_share, gk_changed   (available an hour before)
        news_and_lineups + all three                 (PRIMARY variant)
  * Rule: the primary variant adds value only if its log loss beats "recalibrated" AND the 95%
    paired-bootstrap interval of the difference lies entirely below 0. The other two are
    reported for information. The test season 2025-26 is not touched.

Usage:
    python -m src.api_football download     # first, until complete (about 25 days on the free plan)
    python -m src.experiment_api_lineups
"""

from __future__ import annotations

import difflib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import train_goals_model as tg
from src.api_football import FREE_SEASONS, LEAGUE_IDS, OUT_DIR, progress
from src.evaluate import CLASS_TO_INDEX, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.final_evaluation import bootstrap_log_loss_diff
from src.train_classifier import REPORTS_DIR

HISTORY, MIN_HISTORY, REGULAR_STARTS = 10, 5, 5
ADJUST_ALPHA = 0.01
FIT_SEASONS, TEST_SEASON = ["2223", "2324"], "2425"
NEWS_COLS = ["injured_regulars"]
LINEUP_COLS = ["absent_start_share", "gk_changed"]
VARIANTS = {"recalibrated": [], "injuries": NEWS_COLS, "lineups": LINEUP_COLS,
            "news_and_lineups": NEWS_COLS + LINEUP_COLS}
PRIMARY = "news_and_lineups"


def our_season(api_season: int) -> str:
    return f"{api_season % 100:02d}{(api_season + 1) % 100:02d}"


# --------------------------------------------------------------------------- loading


def load_api(out_dir=OUT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(fixtures, starting XIs, injuries) from the cached API files."""
    league_code = {v: k for k, v in LEAGUE_IDS.items()}
    fixtures, starters, injuries = [], [], []
    for season in FREE_SEASONS:
        for lid in LEAGUE_IDS.values():
            fx_path, inj_path = out_dir / f"fixtures_{lid}_{season}.json", out_dir / f"injuries_{lid}_{season}.json"
            if not fx_path.exists():
                continue
            for f in json.loads(fx_path.read_text(encoding="utf-8"))["response"]:
                if f["fixture"]["status"]["short"] not in ("FT", "AET", "PEN"):
                    continue
                fid = f["fixture"]["id"]
                fixtures.append({"fixture": fid, "League": league_code[lid], "Season": our_season(season),
                                 "Date": pd.Timestamp(f["fixture"]["date"][:10]),
                                 "kickoff": f["fixture"]["timestamp"],
                                 "home_team": f["teams"]["home"]["name"], "away_team": f["teams"]["away"]["name"],
                                 "home_id": f["teams"]["home"]["id"], "away_id": f["teams"]["away"]["id"],
                                 "home_score": f["goals"]["home"], "away_score": f["goals"]["away"]})
                lu_path = out_dir / "lineups" / f"{fid}.json"
                if lu_path.exists():
                    for team in json.loads(lu_path.read_text(encoding="utf-8"))["response"]:
                        for p in team.get("startXI", []):
                            starters.append({"fixture": fid, "team_id": team["team"]["id"],
                                             "player_id": p["player"]["id"], "gk": p["player"].get("pos") == "G"})
            if inj_path.exists():
                for r in json.loads(inj_path.read_text(encoding="utf-8"))["response"]:
                    if r["player"].get("type") == "Missing Fixture":
                        injuries.append({"fixture": r["fixture"]["id"], "team_id": r["team"]["id"],
                                         "player_id": r["player"]["id"]})
    return pd.DataFrame(fixtures), pd.DataFrame(starters), pd.DataFrame(injuries)


# --------------------------------------------------------------------------- features


def team_features(fixtures: pd.DataFrame, starters: pd.DataFrame, injuries: pd.DataFrame) -> pd.DataFrame:
    """One row per team per fixture with line-up features; only earlier matches define 'regulars'.

    Fixtures without a downloaded line-up are skipped (their features stay missing) and do not
    count as history either.
    """
    have_lineup = set(starters["fixture"]) if len(starters) else set()
    xi = {k: g for k, g in starters.groupby(["fixture", "team_id"])} if len(starters) else {}
    missing = injuries.groupby(["fixture", "team_id"])["player_id"].apply(set).to_dict() if len(injuries) else {}
    long = pd.concat([fixtures[["fixture", "kickoff", "home_id"]].rename(columns={"home_id": "team_id"}),
                      fixtures[["fixture", "kickoff", "away_id"]].rename(columns={"away_id": "team_id"})])
    long = long[long["fixture"].isin(have_lineup)].sort_values(["kickoff", "fixture"])

    rows = []
    for team, tm in long.groupby("team_id", sort=False):
        history: list[pd.DataFrame] = []
        for fid in tm["fixture"]:
            today = xi.get((fid, team))
            row = {"fixture": fid, "team_id": team, "history": min(len(history), HISTORY)}
            if today is not None and len(history) >= MIN_HISTORY:
                prev = pd.concat(history[-HISTORY:])
                starts = prev["player_id"].value_counts()
                today_ids = set(today["player_id"])
                row["absent_start_share"] = starts[~starts.index.isin(today_ids)].sum() / starts.sum()
                usual_gk = prev.loc[prev["gk"], "player_id"].mode()
                today_gk = set(today.loc[today["gk"], "player_id"])
                row["gk_changed"] = float(len(usual_gk) > 0 and usual_gk.iloc[0] not in today_gk)
                regulars = set(starts[starts >= REGULAR_STARTS].index)
                row["injured_regulars"] = float(len(regulars & missing.get((fid, team), set())))
            rows.append(row)
            if today is not None:
                history.append(today)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- mapping and base model


def _norm(name: str) -> str:
    for word in ["FC", "CF", "AFC", "Club", "de", "Real", "Deportivo", "RCD", "UD", "SD", "CD", "RC",
                 "Hotspur", "Albion", "United", "City", "Manchester", "Atletico", "Athletic"]:
        name = name.replace(word, " ")
    return " ".join(name.lower().split())


def _similar(api_name: str, our_name: str) -> float:
    """Name similarity; the raw comparison rescues names that normalise to nothing ("Manchester City")."""
    ratio = lambda x, y: difflib.SequenceMatcher(None, x, y).ratio()
    return max(ratio(_norm(api_name), _norm(our_name)), ratio(api_name.lower(), our_name.lower()))


def map_to_project(fixtures: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """Attach our match_id by league, date (+-1 day for time zones) and score, then team-name similarity."""
    out = []
    for f in fixtures.itertuples():
        cand = ours[(ours["League"] == f.League) & ((ours["Date"] - f.Date).abs() <= pd.Timedelta(days=1))
                    & (ours["home_goals"] == f.home_score) & (ours["away_goals"] == f.away_score)]
        if cand.empty:
            continue
        sim = [_similar(f.home_team, h) + _similar(f.away_team, a) for h, a in zip(cand["HomeTeam"], cand["AwayTeam"])]
        best = int(np.argmax(sim))
        out.append({"fixture": f.fixture, "match_id": cand.iloc[best]["match_id"], "name_match": sim[best] / 2})
    m = pd.DataFrame(out)
    # One of our matches can't belong to two API fixtures: keep the better name match.
    return m.sort_values("name_match", ascending=False).drop_duplicates("match_id") if len(m) else m


def out_of_sample_base(features: pd.DataFrame, seasons: list[str]) -> pd.DataFrame:
    """Base expected goals for each season from a model fitted on all EARLIER seasons."""
    parts = []
    for season in seasons:
        fit = features[(features["Season"] < season) & (features["split"] != "warmup")]
        target = features[features["Season"] == season].copy()
        for side, col in tg.TARGETS.items():
            model = tg.make_poisson_regression(alpha=0.1).fit(fit[FEATURE_COLUMNS], fit[col])
            target[f"base_{side}"] = model.predict(target[FEATURE_COLUMNS])
        parts.append(target)
    return pd.concat(parts)


# --------------------------------------------------------------------------- experiment


def _side_frame(df: pd.DataFrame, side: str, cols: list[str]) -> pd.DataFrame:
    opp = "away" if side == "home" else "home"
    X = pd.DataFrame({"log_base": np.log(df[f"base_{side}"])}, index=df.index)
    for c in cols:
        X[f"own_{c}"], X[f"opp_{c}"] = df[f"{side}_{c}"], df[f"{opp}_{c}"]
    return X


def run_variants(train: pd.DataFrame, test: pd.DataFrame, variants: dict | None = None) -> pd.DataFrame:
    y = test["outcome"].map(CLASS_TO_INDEX).to_numpy()
    probas = {}
    for name, cols in (variants or VARIANTS).items():
        lam = {}
        for side in ("home", "away"):
            model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=ADJUST_ALPHA, max_iter=1000))
            model.fit(_side_frame(train, side, cols), train[f"{side}_goals"])
            lam[side] = model.predict(_side_frame(test, side, cols))
        probas[name] = np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam["home"], lam["away"])])
    rows = {}
    for name, p in probas.items():
        m = classification_metrics(y, p)
        rows[name] = {"log_loss": m["log_loss"], "rps": m["rps"], "accuracy": m["accuracy"]}
        if name != "recalibrated":
            d, lo, hi = bootstrap_log_loss_diff(y, p, probas["recalibrated"])
            rows[name].update({"diff_vs_recalibrated": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).T


def build_dataset() -> pd.DataFrame:
    fixtures, starters, injuries = load_api()
    seasons = sorted(fixtures["Season"].unique())
    features = load_features()
    base = out_of_sample_base(features, seasons)
    mapping = map_to_project(fixtures, base)
    print(f"API fixtures {len(fixtures)}, with line-ups {starters['fixture'].nunique() if len(starters) else 0}, "
          f"matched to our data {len(mapping)} (lowest name similarity {mapping['name_match'].min():.2f})")

    tf = team_features(fixtures, starters, injuries)
    df = fixtures.merge(mapping, on="fixture")
    for side in ("home", "away"):
        side_tf = tf.rename(columns={c: f"{side}_{c}" for c in tf.columns if c not in ("fixture", "team_id")})
        df = df.merge(side_tf, left_on=["fixture", f"{side}_id"], right_on=["fixture", "team_id"], how="left") \
               .drop(columns="team_id")
    df = df.merge(base[["match_id", "Season", "outcome", "home_goals", "away_goals", "base_home", "base_away"]],
                  on="match_id", suffixes=("_api", ""))
    cols = [f"{s}_{c}" for s in ("home", "away") for c in NEWS_COLS + LINEUP_COLS]
    return df.dropna(subset=cols)


def main() -> None:
    done, total = progress()
    if total == 0 or done < total:
        print(f"Line-ups downloaded: {done}/{total}. Finish `python -m src.api_football download` first; "
              "the experiment runs once, on complete data.")
        return
    df = build_dataset()
    train, test = df[df["Season"].isin(FIT_SEASONS)], df[df["Season"] == TEST_SEASON]
    print(f"Eligible matches: fit {len(train)} ({', '.join(FIT_SEASONS)}), test {len(test)} ({TEST_SEASON})\n")
    print("Feature summary (home side, all eligible matches):")
    print(df[[f"home_{c}" for c in NEWS_COLS + LINEUP_COLS]].describe().T[["mean", "50%", "max"]].round(3).to_string(), "\n")

    results = run_variants(train, test).astype(float)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "api_lineup_experiment.csv")
    print(f"Test season {TEST_SEASON} (outcome probabilities from the score matrix):")
    print(results.round(4).to_string())
    r = results.loc[PRIMARY]
    adopted = r["diff_vs_recalibrated"] < 0 and r["ci_high"] < 0
    print(f"\nDecision (primary variant '{PRIMARY}'): "
          + ("team news and line-ups ADD value" if adopted else "no improvement with a 95% interval below 0"))


if __name__ == "__main__":
    main()
