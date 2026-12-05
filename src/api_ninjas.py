"""Current-season European fixtures from API Ninjas (free plan: the current season only).

Used for live predictions: did a team play in the Champions League, Europa League or Conference
League in the 4 days before a league match, or does it play one in the 4 days after?
The key is read from API_NINJAS_KEY (on Windows also from the user's saved variables) and is
never printed. Responses are cached for a day in data/external/api_ninjas/ (git-ignored).

Usage:
    python -m src.api_ninjas            # refresh the cache and list the next European matches
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

from src.data_loader import CURRENT_SEASON, PROJECT_ROOT

BASE = "https://api.api-ninjas.com/v1/soccermatches"
COMPETITIONS = ["ucl", "uel", "uecl"]
CACHE_DIR = PROJECT_ROOT / "data" / "external" / "api_ninjas"
CACHE_HOURS = 20
SEASON = 2000 + int(CURRENT_SEASON[:2])  # API Ninjas numbers a season by its starting year
WINDOW_DAYS = 4


def api_key() -> str:
    key = os.environ.get("API_NINJAS_KEY")
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "API_NINJAS_KEY")[0]
        except OSError:
            key = None
    if not key:
        raise RuntimeError("API_NINJAS_KEY is not set. Save it with: setx API_NINJAS_KEY \"<your key>\"")
    return key


def _get(**params) -> list[dict]:
    req = urllib.request.Request(f"{BASE}?{urllib.parse.urlencode(params)}", headers={"X-Api-Key": api_key()})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    if isinstance(data, dict):  # an error message instead of a list of matches
        raise RuntimeError(f"API Ninjas: {data}")
    return data


def _season(comp: str, refresh: bool = False, max_age_hours: float = CACHE_HOURS) -> list[dict]:
    """Every match of one competition this season (50 per page), cached in CACHE_DIR."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{comp}.json"
    fresh = path.exists() and time.time() - path.stat().st_mtime < max_age_hours * 3600
    if refresh or not fresh:
        matches, offset = [], 0
        while True:
            page = _get(league=comp, season=SEASON, offset=offset)  # without season: today only
            matches += page
            if len(page) < 50:
                break
            offset += 50
        path.write_text(json.dumps(matches, ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def european_matches(refresh: bool = False) -> pd.DataFrame:
    """All current-season European matches (team names, kickoff in UTC), cached for a day."""
    rows = []
    for comp in COMPETITIONS:
        for m in _season(comp, refresh):
            if m.get("status") in ("canceled", "postponed"):
                continue
            for side in ("home_team", "away_team"):
                rows.append({"competition": comp, "team": m[side]["name"], "start": pd.Timestamp(m["start_time"])})
    return pd.DataFrame(rows, columns=["competition", "team", "start"])


# football-data.co.uk spelling -> API Ninjas spelling, where they differ. Fuzzy matching is not
# used: it pairs "Ath Madrid" with "Real Madrid". A team missing from here and not spelled the same
# is treated as not playing in Europe.
ALIASES = {
    "Man City": "Manchester City", "Man United": "Manchester United", "Newcastle": "Newcastle United",
    "Tottenham": "Tottenham Hotspur", "West Ham": "West Ham United", "Wolves": "Wolverhampton Wanderers",
    "Brighton": "Brighton & Hove Albion", "Nott'm Forest": "Nottingham Forest", "Bournemouth": "AFC Bournemouth",
    "Leeds": "Leeds United", "Ipswich": "Ipswich Town", "Leicester": "Leicester City",
    "Ath Madrid": "Atlético Madrid", "Ath Bilbao": "Athletic Club", "Sociedad": "Real Sociedad",
    "Betis": "Real Betis", "Celta": "Celta Vigo", "Vallecano": "Rayo Vallecano", "Espanol": "Espanyol",
    "Alaves": "Alavés", "Leganes": "Leganés", "La Coruna": "Deportivo", "Sp Gijon": "Sporting Gijón",
    "Hull": "Hull City", "Coventry": "Coventry City", "Santander": "Racing Santander",
    "Inter": "Internazionale", "Milan": "AC Milan", "Roma": "AS Roma",
}


def _plain(name: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).lower().strip()


def match_team(our_name: str, names: list[str]) -> str | None:
    """API Ninjas name for a football-data.co.uk team name, or None if the team isn't in Europe."""
    wanted = _plain(ALIASES.get(our_name, our_name))
    for n in names:
        if _plain(n) == wanted:
            return n
    return None


def europe_context(team: str, kickoff: pd.Timestamp, matches: pd.DataFrame) -> dict:
    """European matches of `team` within WINDOW_DAYS before and after a league kickoff (UTC)."""
    name = match_team(team, sorted(matches["team"].unique()))
    if name is None:
        return {"in_europe": False, "before": None, "after": None}
    own = matches[matches["team"] == name]
    kickoff = pd.Timestamp(kickoff, tz="UTC") if pd.Timestamp(kickoff).tzinfo is None else pd.Timestamp(kickoff)
    w = pd.Timedelta(days=WINDOW_DAYS)
    before = own[(own["start"] < kickoff) & (own["start"] >= kickoff - w)]
    after = own[(own["start"] > kickoff) & (own["start"] <= kickoff + w)]
    pick = lambda d: None if d.empty else (d.iloc[0]["competition"].upper(), d.iloc[0]["start"])
    return {"in_europe": True, "name": name, "before": pick(before.sort_values("start", ascending=False)),
            "after": pick(after.sort_values("start"))}


# Project league code -> API Ninjas league value.
LEAGUE_CODES = {"E0": "epl", "SP1": "laliga", "I1": "seriea"}


def league_matches(our_teams: dict[str, list[str]], refresh: bool = False, max_age_hours: float = 1) -> pd.DataFrame:
    """This season's league matches from API Ninjas with OUR team names (football-data spelling).

    our_teams: league code -> current team names in the project's data. Matches whose teams can't be
    mapped are dropped rather than guessed. Columns: League, start (UTC), status, home, away, hg, ag.
    Scores are filled only for finished matches (the free plan hides live scores).
    """
    rows = []
    for league, comp in LEAGUE_CODES.items():
        raw = _season(comp, refresh, max_age_hours)
        names = sorted({m[s]["name"] for m in raw for s in ("home_team", "away_team")})
        to_ours = {match_team(t, names): t for t in our_teams.get(league, [])}
        to_ours.pop(None, None)
        for m in raw:
            h, a = to_ours.get(m["home_team"]["name"]), to_ours.get(m["away_team"]["name"])
            if h is None or a is None:
                continue
            final = m.get("status") == "final"
            rows.append({"League": league, "start": pd.Timestamp(m["start_time"]), "status": m.get("status"),
                         "home": h, "away": a, "hg": m.get("home_score") if final else None,
                         "ag": m.get("away_score") if final else None})
    return pd.DataFrame(rows, columns=["League", "start", "status", "home", "away", "hg", "ag"])


COMPETITION_NAMES = {"ucl": "Champions League", "uel": "Europa League", "uecl": "Conference League"}


def schedule_note(team: str, now: pd.Timestamp, matches: pd.DataFrame) -> str | None:
    """'last European match ..., next ...' for one team, or None if it isn't in Europe this season."""
    name = match_team(team, sorted(matches["team"].unique()))
    if name is None:
        return None
    own = matches[matches["team"] == name].sort_values("start")
    past, future = own[own["start"] <= now], own[own["start"] > now]
    fmt = lambda r: f"{COMPETITION_NAMES[r['competition']]} {r['start']:%d.%m %H:%M} UTC"
    parts = [f"last {fmt(past.iloc[-1])}" if len(past) else None, f"next {fmt(future.iloc[0])}" if len(future) else None]
    return ", ".join(p for p in parts if p) or None


if __name__ == "__main__":
    m = european_matches(refresh=True)
    upcoming = m[m["start"] > pd.Timestamp.now(tz="UTC")].sort_values("start").head(12)
    print(f"{len(m) // 2} European matches this season; next ones:")
    print(upcoming.to_string(index=False))
