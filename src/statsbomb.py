"""Download StatsBomb Open Data for the 2015/16 Premier League and La Liga and keep only what we need.

StatsBomb Open Data (https://github.com/statsbomb/open-data) is free for research under the
StatsBomb Public Data User Agreement: the data must not be redistributed (so it is downloaded
here and never committed) and any published analysis must credit StatsBomb with its logo.

Event files are large (about 3 MB per match), so each is parsed straight away and only the shots
are kept. Output, in data/external/statsbomb/ (git-ignored):
    matches.csv   one row per match
    lineups.csv   one row per player per match: starter flag, minutes, goalkeeper flag
    shots.csv     one row per shot: player, team, StatsBomb xG, goal, penalty

Usage:
    python -m src.statsbomb
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.data_loader import PROJECT_ROOT

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
OUT_DIR = PROJECT_ROOT / "data" / "external" / "statsbomb"
# (competition_id, season_id) -> our league code. 2015/16 is the only season with every match of both leagues.
COMPETITIONS = {(2, 27): "E0", (11, 27): "SP1"}
SEASON = "1516"


def _get(url: str):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def _minute(clock: str | None, default: float) -> float:
    if not clock:
        return default
    m, s = clock.split(":")
    return int(m) + int(s) / 60


def parse_lineups(match_id: int, raw: list[dict]) -> list[dict]:
    rows = []
    for team in raw:
        for p in team["lineup"]:
            positions = p.get("positions", [])
            starter = any(pos.get("start_reason") == "Starting XI" for pos in positions)
            minutes = sum(max(0.0, _minute(pos.get("to"), 90.0) - _minute(pos.get("from"), 0.0)) for pos in positions)
            first = positions[0]["position"] if positions else None
            rows.append({"match_id": match_id, "team": team["team_name"], "player_id": p["player_id"],
                         "player": p["player_name"], "starter": starter, "minutes": round(min(minutes, 120.0), 2),
                         "goalkeeper": starter and first == "Goalkeeper"})
    return rows


def parse_shots(match_id: int, events: list[dict]) -> list[dict]:
    rows = []
    for e in events:
        if e.get("type", {}).get("name") != "Shot":
            continue
        shot = e.get("shot", {})
        rows.append({"match_id": match_id, "team": e["team"]["name"], "player_id": e["player"]["id"],
                     "xg": shot.get("statsbomb_xg", 0.0), "goal": shot.get("outcome", {}).get("name") == "Goal",
                     "penalty": shot.get("type", {}).get("name") == "Penalty"})
    return rows


def _fetch_match(match_id: int) -> tuple[list[dict], list[dict]]:
    lineups = parse_lineups(match_id, _get(f"{BASE}/lineups/{match_id}.json"))
    shots = parse_shots(match_id, _get(f"{BASE}/events/{match_id}.json"))
    return lineups, shots


def download() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matches = []
    for (comp, season), league in COMPETITIONS.items():
        for m in _get(f"{BASE}/matches/{comp}/{season}.json"):
            matches.append({"match_id": m["match_id"], "League": league, "Season": SEASON,
                            "Date": m["match_date"], "kick_off": m.get("kick_off"),
                            "home_team": m["home_team"]["home_team_name"], "away_team": m["away_team"]["away_team_name"],
                            "home_score": m["home_score"], "away_score": m["away_score"]})
    matches = pd.DataFrame(matches).sort_values(["Date", "kick_off", "match_id"]).reset_index(drop=True)
    matches.to_csv(OUT_DIR / "matches.csv", index=False)
    print(f"{len(matches)} matches; downloading lineups and events (about 3 MB each)...")

    lineups, shots = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (lu, sh) in enumerate(pool.map(_fetch_match, matches["match_id"]), 1):
            lineups += lu
            shots += sh
            if i % 100 == 0:
                print(f"  {i}/{len(matches)}")
    pd.DataFrame(lineups).to_csv(OUT_DIR / "lineups.csv", index=False)
    pd.DataFrame(shots).to_csv(OUT_DIR / "shots.csv", index=False)
    print(f"Wrote {OUT_DIR}: {len(lineups)} player rows, {len(shots)} shots")


if __name__ == "__main__":
    download()
