"""Benchmark: how do the model's probabilities compare with the betting market's?

Odds are NOT model inputs; they are only a yardstick. Market probabilities come from the average
odds across bookmakers in the raw football-data.co.uk files:
    early    AvgH / AvgD / AvgA     collected a few days before the match (roughly when our
                                    prediction would be made)
    closing  AvgCH / AvgCD / AvgCA  just before kickoff, after line-ups and late news
Implied probabilities 1/odds sum to slightly more than 1 (the bookmaker's margin); they are
divided by that sum ("proportional" margin removal).

Compared on the test season (2025-26) and the current season (2026-27), which the final models
never trained on. A fixed 50/50 average of model and early market checks whether the model knows
anything the market doesn't: if the blend beats the market alone, it does.

Usage:
    python -m src.benchmark_odds
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from src import train_goals_model as tg
from src.data_loader import LEAGUES, _decode, parse_match_dates, raw_path
from src.evaluate import CLASS_TO_INDEX, CLASSES, classification_metrics
from src.feature_engineering import FEATURE_COLUMNS, load_features
from src.final_evaluation import FINAL_GOALS_FILE, bootstrap_log_loss_diff
from src.train_classifier import REPORTS_DIR

ODDS = {"early": ["AvgH", "AvgD", "AvgA"], "closing": ["AvgCH", "AvgCD", "AvgCA"]}
BLEND_WEIGHT = 0.5  # fixed in advance, not tuned


def implied_probabilities(odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(probabilities with the margin removed, bookmaker margin per match)."""
    inverse = 1.0 / np.asarray(odds, dtype=float)
    total = inverse.sum(axis=1, keepdims=True)
    return inverse / total, total[:, 0] - 1.0


def load_odds(league: str, season: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(_decode(raw_path(league, season).read_bytes())))
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    out = df[["HomeTeam", "AwayTeam"] + ODDS["early"] + ODDS["closing"]].copy()
    out["Date"] = parse_match_dates(df["Date"])
    out["League"] = league
    for col in ["HomeTeam", "AwayTeam"]:
        out[col] = out[col].str.strip()
    return out


def model_probabilities(frame: pd.DataFrame) -> np.ndarray:
    models = tg.load_goals_artifact(FINAL_GOALS_FILE)["models"]
    lam_h, lam_a = tg.predict_expected_goals(models, frame[FEATURE_COLUMNS])
    return np.array([tg.outcome_probabilities(tg.score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])


def compare(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    y = frame["outcome"].map(CLASS_TO_INDEX).to_numpy()
    probas = {"model": model_probabilities(frame)}
    for name, cols in ODDS.items():
        probas[f"market_{name}"], _ = implied_probabilities(frame[cols].to_numpy())
    probas["blend_50_50"] = BLEND_WEIGHT * probas["model"] + (1 - BLEND_WEIGHT) * probas["market_early"]

    table = pd.DataFrame({k: {m: v for m, v in classification_metrics(y, p).items()
                              if m in ("log_loss", "rps", "accuracy")} for k, p in probas.items()}).T
    diffs = []
    for a, b in [("model", "market_early"), ("model", "market_closing"),
                 ("market_closing", "market_early"), ("blend_50_50", "market_early")]:
        d, lo, hi = bootstrap_log_loss_diff(y, probas[a], probas[b])
        diffs.append({"A": a, "B": b, "diff": d, "ci_low": lo, "ci_high": hi})
    return table, pd.DataFrame(diffs), probas


def disagreements(frame: pd.DataFrame, probas: dict, n: int = 8) -> pd.DataFrame:
    gap = probas["model"][:, 0] - probas["market_early"][:, 0]
    idx = np.argsort(-np.abs(gap))[:n]
    out = frame.iloc[idx][["Date", "HomeTeam", "AwayTeam", "home_goals", "away_goals"]].copy()
    out["model_home_win"] = probas["model"][idx, 0].round(3)
    out["market_home_win"] = probas["market_early"][idx, 0].round(3)
    return out


def main() -> None:
    features = load_features()
    # Only the evaluated seasons; older files store odds under other column names (e.g. BbAvH).
    seasons = features.loc[features["split"].isin(["test", "live"]), "Season"].unique()
    odds = pd.concat([load_odds(lg, s) for lg in LEAGUES for s in seasons])
    frame = features.merge(odds, on=["League", "Date", "HomeTeam", "AwayTeam"], how="left")
    missing = frame[ODDS["early"] + ODDS["closing"]].isna().any(axis=1)

    _, margins = implied_probabilities(frame.loc[~missing & (frame["split"] == "test"), ODDS["early"]].to_numpy())
    print(f"Average bookmaker margin (early odds, test season): {margins.mean():.1%}\n")

    rows = []
    for split, label in [("test", "TEST 2025-26"), ("live", "CURRENT SEASON 2026-27")]:
        part = frame[(frame["split"] == split) & ~missing].reset_index(drop=True)
        print(f"{label}: {len(part)} matches with odds "
              f"({int(((frame['split'] == split) & missing).sum())} without)")
        table, diffs, probas = compare(part)
        print(table.round(4).to_string())
        print("\nLog-loss difference A - B (negative = A better), 95% bootstrap interval:")
        for r in diffs.itertuples():
            print(f"  {r.A:15s} vs {r.B:15s} {r.diff:+.4f}  [{r.ci_low:+.4f}, {r.ci_high:+.4f}]")
        if split == "test":
            print("\nLargest disagreements on home-win probability (model vs early market):")
            print(disagreements(part, probas).to_string(index=False))
        print()
        rows += [{"split": split, "source": k, **v} for k, v in table.to_dict("index").items()]
        rows += [{"split": split, "source": f"{r.A} vs {r.B}", "diff": r.diff, "ci_low": r.ci_low, "ci_high": r.ci_high}
                 for r in diffs.itertuples()]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "odds_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
