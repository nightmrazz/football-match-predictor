"""Prediction journal: record forecasts before the matches, score them once the results are in.

A handful of matches says almost nothing about a model (2 of 3 right happens by luck about 40% of
the time even for a coin-flip-level model). The journal collects every prediction made with
`python -m src.predict` so that, after a few months, accuracy and log loss rest on dozens of
matches instead of a memory of the last weekend.

Each row stores what the model said and `data_through`, the last match date in the data used for
the prediction. A logged prediction is matched to the first real fixture with the same home and
away team played AFTER `data_through`, so the result of the match itself can never have been in
the model's input. Predictions for dates already in the data (retrospective ones) are not logged.

Market comparison: the early average bookmaker odds (AvgH/AvgD/AvgA, collected days before the
match) from the same football-data.co.uk file, with the margin removed. Odds are only a yardstick.

Usage:
    python -m src.predict --home "Valencia" --away "Osasuna"   # logs automatically
    python -m src.journal                                       # score everything that has a result
    python -m src.journal --import site_journal.csv             # add predictions saved on the website
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT, load_processed

JOURNAL_FILE = PROJECT_ROOT / "reports" / "prediction_journal.csv"
COLUMNS = ["logged_at", "data_through", "league", "home", "away", "p_home", "p_draw", "p_away",
           "xg_home", "xg_away", "source"]
OUTCOME_INDEX = {"H": 0, "D": 1, "A": 2}
MIN_FOR_INTERVAL = 20  # below this a confidence interval is meaningless; only counts are shown
SCORE_TIE_GAP = 0.003  # an exact score counts as guessed if it was the most likely one or this close to it


def log_prediction(p, data_through: pd.Timestamp, league: str, source: str = "cli",
                   path: Path = JOURNAL_FILE) -> None:
    """Append one prediction (a src.predict.Prediction) to the journal CSV."""
    row = {"logged_at": datetime.now().isoformat(timespec="seconds"),
           "data_through": pd.Timestamp(data_through).date().isoformat(), "league": league,
           "home": p.home, "away": p.away,
           "p_home": round(float(p.probabilities[0]), 4), "p_draw": round(float(p.probabilities[1]), 4),
           "p_away": round(float(p.probabilities[2]), 4),
           "xg_home": round(p.expected_goals[0], 3), "xg_away": round(p.expected_goals[1], 3), "source": source}
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


SITE_FILE = PROJECT_ROOT / "reports" / "site_predictions.csv"  # written by the website's GitHub auto-save


def load_journal(path: Path = JOURNAL_FILE, site_path: Path | None = None) -> pd.DataFrame:
    """The journal; for the default journal also the predictions auto-saved from the website.

    A prediction present in both (auto-saved and also imported from a CSV) counts once.
    """
    if site_path is None and path == JOURNAL_FILE:
        site_path = SITE_FILE
    parts = [pd.read_csv(p) for p in (path, site_path) if p is not None and Path(p).exists()]
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    j = pd.concat(parts, ignore_index=True)[COLUMNS]
    j = j.drop_duplicates(subset=["logged_at", "home", "away"], keep="last").reset_index(drop=True)
    j["data_through"] = pd.to_datetime(j["data_through"])
    return j


def attach_results(journal: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per fixture: the latest prediction made before it, joined with the real result.

    Fixtures not played yet are kept with empty result columns.
    """
    rows = []
    for r in journal.itertuples(index=False):
        played = matches[(matches["HomeTeam"] == r.home) & (matches["AwayTeam"] == r.away)
                         & (matches["Date"] > r.data_through)]
        row = r._asdict()
        if played.empty:
            row.update({"Date": pd.NaT, "FTHG": np.nan, "FTAG": np.nan, "FTR": None})
        else:
            m = played.iloc[0]
            row.update({"Date": m["Date"], "FTHG": m["FTHG"], "FTAG": m["FTAG"], "FTR": m["FTR"],
                        "provisional": bool(m.get("provisional", False))})
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Several predictions of the same fixture: keep the one made with the most recent data.
    out["_key"] = out["home"] + "|" + out["away"] + "|" + out["Date"].astype(str)
    out = out.sort_values(["data_through", "logged_at"]).drop_duplicates("_key", keep="last")
    return out.drop(columns="_key").sort_values(["Date", "logged_at"], na_position="last").reset_index(drop=True)


def score(scored: pd.DataFrame) -> pd.DataFrame:
    """Per-match metrics for rows that have a result."""
    done = scored[scored["FTR"].notna()].copy()
    proba = done[["p_home", "p_draw", "p_away"]].to_numpy(dtype=float)
    y = done["FTR"].map(OUTCOME_INDEX).to_numpy()
    idx = np.arange(len(done))
    done["p_actual"] = proba[idx, y]
    done["log_loss"] = -np.log(np.clip(done["p_actual"], 1e-15, 1))
    done["hit"] = proba.argmax(axis=1) == y
    cum_p, cum_y = np.cumsum(proba, axis=1)[:, :2], np.eye(3)[y].cumsum(axis=1)[:, :2]
    done["rps"] = ((cum_p - cum_y) ** 2).sum(axis=1) / 2
    if {"xg_home", "xg_away", "FTHG", "FTAG"} <= set(done.columns):
        done["score_hit"] = [score_guessed(h, a, hg, ag) for h, a, hg, ag in
                             zip(done["xg_home"], done["xg_away"], done["FTHG"], done["FTAG"])]
    else:
        done["score_hit"] = False
    return done


def score_guessed(xg_home: float, xg_away: float, home_goals: int, away_goals: int) -> bool:
    """True if the actual score was the most likely one in the score matrix, or tied with it (SCORE_TIE_GAP)."""
    from src.train_goals_model import score_matrix
    m = score_matrix(float(xg_home), float(xg_away))
    hg, ag = int(home_goals), int(away_goals)
    return hg < m.shape[0] and ag < m.shape[1] and m.max() - m[hg, ag] < SCORE_TIE_GAP


def add_market(done: pd.DataFrame) -> pd.DataFrame:
    """Attach early market probabilities where the raw file has odds for the match."""
    from src.benchmark_odds import ODDS, implied_probabilities, load_odds
    from src.data_loader import CURRENT_SEASON, LEAGUES

    odds = []
    for league in LEAGUES:
        try:
            odds.append(load_odds(league, CURRENT_SEASON))
        except (FileNotFoundError, KeyError):
            continue
    if not odds:
        done["p_market_actual"] = np.nan
        return done
    odds = pd.concat(odds).rename(columns={"HomeTeam": "home", "AwayTeam": "away", "League": "league"})
    merged = done.merge(odds, on=["league", "Date", "home", "away"], how="left")
    have = merged[ODDS["early"]].notna().all(axis=1).to_numpy()
    merged["p_market_actual"] = np.nan
    if have.any():
        mp, _ = implied_probabilities(merged.loc[have, ODDS["early"]].to_numpy())
        y = merged.loc[have, "FTR"].map(OUTCOME_INDEX).to_numpy()
        merged.loc[have, "p_market_actual"] = mp[np.arange(len(y)), y]
    return merged.drop(columns=ODDS["early"] + ODDS["closing"])


def summary(done: pd.DataFrame) -> list[str]:
    n = len(done)
    lines = [f"Scored predictions: {n}",
             f"  Outcome guessed (highest probability): {int(done['hit'].sum())}/{n} = {done['hit'].mean():.0%}",
             f"  Expected by the model itself:           {done[['p_home', 'p_draw', 'p_away']].max(axis=1).mean():.0%}",
             f"  Exact score guessed (most likely, or tied with it): {int(done['score_hit'].sum())}/{n}",
             f"  Log loss {done['log_loss'].mean():.3f}   RPS {done['rps'].mean():.3f}"
             "   (test season 2025-26: log loss 1.007, accuracy 51%)"]
    m = done[done["p_market_actual"].notna()]
    if len(m):
        market_ll = -np.log(m["p_market_actual"]).mean()
        lines.append(f"  On the {len(m)} matches with bookmaker odds: model log loss {m['log_loss'].mean():.3f}, "
                     f"market {market_ll:.3f} (lower is better)")
    if n < MIN_FOR_INTERVAL:
        lines.append(f"\nOnly {n} matches: differences this small are mostly luck. "
                     f"Wait for at least {MIN_FOR_INTERVAL} before drawing conclusions.")
    else:
        rng = np.random.default_rng(0)
        means = [rng.choice(done["log_loss"].to_numpy(), n).mean() for _ in range(2000)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        lines.append(f"  95% bootstrap interval for the log loss: [{lo:.3f}, {hi:.3f}]")
    return lines


def import_site_journal(source: Path, path: Path = JOURNAL_FILE) -> tuple[int, int]:
    """Append predictions exported from the website ("Скачать CSV"); returns (added, already there)."""
    new = pd.read_csv(source)
    missing = [c for c in COLUMNS if c not in new.columns]
    if missing:
        raise ValueError(f"{source} is not a journal export: missing columns {missing}")
    new = new[COLUMNS].assign(source="site")
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    key = lambda df: df["logged_at"].astype(str) + "|" + df["home"] + "|" + df["away"]
    fresh = new[~key(new).isin(set(key(old)))]
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(fresh), len(new) - len(fresh)


def with_provisional_results(matches: pd.DataFrame) -> pd.DataFrame:
    """football-data.co.uk results plus, where it has not caught up yet, final scores from API Ninjas.

    Provisional rows are flagged; once football-data.co.uk has the match, its row is used instead.
    Without an API Ninjas key (or network) the football-data results are returned unchanged.
    """
    try:
        from src.api_ninjas import league_matches
        current = matches[matches["Season"] == matches["Season"].max()]
        teams = {lg: sorted(set(current.loc[current["League"] == lg, "HomeTeam"])) for lg in current["League"].unique()}
        lm = league_matches(teams)
    except Exception:
        return matches
    done = lm[(lm["status"] == "final") & (lm["start"].dt.tz_localize(None).dt.normalize() > matches["Date"].max())]
    if done.empty:
        return matches
    extra = pd.DataFrame({"League": done["League"], "Date": done["start"].dt.tz_localize(None).dt.normalize(),
                          "HomeTeam": done["home"], "AwayTeam": done["away"],
                          "FTHG": done["hg"].astype(int), "FTAG": done["ag"].astype(int), "provisional": True})
    extra["FTR"] = np.select([extra["FTHG"] > extra["FTAG"], extra["FTHG"] == extra["FTAG"]], ["H", "D"], "A")
    return pd.concat([matches.assign(provisional=False), extra], ignore_index=True).sort_values("Date", kind="mergesort")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", type=Path, default=JOURNAL_FILE, help="Journal CSV")
    parser.add_argument("--import", dest="import_file", type=Path, metavar="CSV",
                        help="add predictions saved on the website (its 'Скачать CSV' file), then report")
    args = parser.parse_args(argv)

    if args.import_file:
        try:
            added, skipped = import_site_journal(args.import_file, args.path)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}")
            return 2
        print(f"Imported {added} predictions from the website ({skipped} were already in the journal).\n")

    journal = load_journal(args.path)
    if journal.empty:
        print(f"No predictions logged yet ({args.path}). Make one with `python -m src.predict`.")
        return 0
    scored = attach_results(journal, with_provisional_results(load_processed()))
    pending = scored[scored["FTR"].isna()]
    done = score(scored)
    if not done.empty:
        done = add_market(done)
        table = done.assign(
            date=done["Date"].dt.date, match=done["home"] + " - " + done["away"],
            result=done["FTHG"].astype(int).astype(str) + ":" + done["FTAG"].astype(int).astype(str)
                   + np.where(done.get("provisional", pd.Series(False, index=done.index)).eq(True), "*", ""),
            model_H_D_A=[f"{h:.0%}/{d:.0%}/{a:.0%}" for h, d, a in zip(done["p_home"], done["p_draw"], done["p_away"])],
            p_result=done["p_actual"].map("{:.0%}".format),
            market=done["p_market_actual"].map(lambda v: "-" if pd.isna(v) else f"{v:.0%}"),
            hit=done["hit"].map({True: "yes", False: "no"}),
            score=done["score_hit"].map({True: "yes", False: "no"}),
            log_loss=done["log_loss"].round(2))
        print(table[["date", "match", "result", "model_H_D_A", "p_result", "market", "hit", "score", "log_loss"]]
              .to_string(index=False))
        print("\n(p_result / market: probability the model / the bookmakers gave to what actually happened;"
              "\n * provisional result from API Ninjas, bookmaker odds come with football-data.co.uk)\n")
        print("\n".join(summary(done)))
    if len(pending):
        print(f"\nWaiting for results ({len(pending)}): "
              + ", ".join(f"{h} - {a}" for h, a in zip(pending["home"], pending["away"])))
        print("Results appear after `python -m src.data_loader update` (football-data.co.uk adds them within a few days).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
