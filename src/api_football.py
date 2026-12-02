"""Minimal API-Football (api-sports.io) client and a plan check.

The API key is read from the APISPORTS_KEY environment variable (on Windows also from the user's
saved variables, so a fresh `setx` works without restarting). It is never printed or written
to a file. Data downloaded from the API is not committed to the repository.

The free plan covers seasons 2022-2024 only (not the current one) and has no batch requests, so
`download` fetches, for both leagues and seasons 2022/23-2024/25:
    fixtures   one request per league-season
    European   Champions League, Europa League and Conference League fixtures, one request per
               competition-season (for the fixture-congestion experiment)
    injuries   one request per league-season (players listed as missing or doubtful per fixture)
    line-ups   one request per fixture (about 2,280), the slow part: ~25 days at 100 requests a day
Everything is cached in data/external/api_football/ (git-ignored), so each run continues where the
last one stopped and quits when the daily quota is nearly used up.

Usage:
    python -m src.api_football check     # about 6 requests: plan, seasons, a recent fixture's line-ups
    python -m src.api_football download  # resumable; run once a day until it reports "complete"
    python -m src.api_football progress  # what has been downloaded (no requests)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from src.data_loader import PROJECT_ROOT

BASE = "https://v3.football.api-sports.io"
LEAGUE_IDS = {"E0": 39, "SP1": 140}  # Premier League, La Liga
FREE_SEASONS = [2022, 2023, 2024]     # API season = starting year: 2022 is our "2223"
EUROPEAN_IDS = {"UCL": 2, "UEL": 3, "UECL": 848}
OUT_DIR = PROJECT_ROOT / "data" / "external" / "api_football"
RESERVE = 5        # requests left untouched each day (for a manual check)
PAUSE_SECONDS = 7  # the free plan allows about 10 requests a minute


def api_key() -> str:
    key = os.environ.get("APISPORTS_KEY")
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "APISPORTS_KEY")[0]
        except OSError:
            key = None
    if not key:
        raise SystemExit("APISPORTS_KEY is not set. Save it with: setx APISPORTS_KEY \"<your key>\"")
    return key


def get(endpoint: str, **params) -> dict:
    url = f"{BASE}/{endpoint}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    req = urllib.request.Request(url, headers={"x-apisports-key": api_key()})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
        remaining = r.headers.get("x-ratelimit-requests-remaining")
    if remaining is not None:
        data["_remaining_today"] = remaining
    return data


def _errors(data: dict) -> str | None:
    err = data.get("errors")
    return json.dumps(err, ensure_ascii=False) if err else None


def check() -> None:
    status = get("status")
    if _errors(status):
        print("Status error:", _errors(status))
        return
    r = status["response"]
    sub, req = r.get("subscription", {}), r.get("requests", {})
    print(f"Plan: {sub.get('plan')}  active: {sub.get('active')}  "
          f"requests today: {req.get('current')}/{req.get('limit_day')}\n")

    for code, lid in LEAGUE_IDS.items():
        data = get("leagues", id=lid)
        if _errors(data):
            print(code, "error:", _errors(data))
            continue
        seasons = data["response"][0]["seasons"]
        print(f"{code}: seasons in the API {seasons[0]['year']}..{seasons[-1]['year']}")
        for s in seasons[-3:]:
            cov = s["coverage"]["fixtures"]
            print(f"  {s['year']} current={s['current']} lineups={cov.get('lineups')} "
                  f"player_stats={cov.get('statistics_players')} injuries={s['coverage'].get('injuries')}")

    print("\nCan the free plan read the current season (2026) and an older one (2023)?")
    for season in (2026, 2023):
        data = get("fixtures", league=LEAGUE_IDS["E0"], season=season, status="FT", last=1) if season == 2026 else \
            get("fixtures", league=LEAGUE_IDS["E0"], season=season, round="Regular Season - 1")
        err = _errors(data)
        if err:
            print(f"  season {season}: refused - {err}")
            continue
        fx = data["response"]
        print(f"  season {season}: {len(fx)} fixtures returned")
        if season == 2026 and fx:
            f = fx[0]
            fid = f["fixture"]["id"]
            print(f"    e.g. {f['fixture']['date'][:10]} {f['teams']['home']['name']} - {f['teams']['away']['name']}")
            lu = get("fixtures/lineups", fixture=fid)
            print("    line-ups:", _errors(lu) or f"{len(lu['response'])} teams, "
                  f"{sum(len(t['startXI']) for t in lu['response'])} starters")
            inj = get("injuries", fixture=fid)
            print("    injuries/absences:", _errors(inj) or f"{len(inj['response'])} players listed")
            print(f"\nRequests left today: {inj.get('_remaining_today')}")


class QuotaExhausted(Exception):
    pass


def _fetch_json(path, endpoint: str, **params) -> dict | None:
    """Download once into `path`; returns the cached copy on later runs."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            data = get(endpoint, **params)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 2:
                time.sleep(60)
                continue
            raise
        err = data.get("errors")
        if err and any(k in str(err).lower() for k in ("ratelimit", "too many")) and attempt < 2:
            time.sleep(60)
            continue
        if err and "requests" in str(err).lower():
            raise QuotaExhausted(str(err))
        if err:
            raise RuntimeError(f"{endpoint} {params}: {err}")
        path.parent.mkdir(parents=True, exist_ok=True)
        remaining = data.pop("_remaining_today", None)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(PAUSE_SECONDS)
        if remaining is not None and int(remaining) <= RESERVE:
            raise QuotaExhausted(f"{remaining} requests left today")
        return data
    raise RuntimeError(f"{endpoint} {params}: rate limited three times")


def fixture_ids() -> list[int]:
    """Finished fixtures from the cached fixture lists, oldest season first."""
    ids = []
    for season in FREE_SEASONS:
        for lid in LEAGUE_IDS.values():
            path = OUT_DIR / f"fixtures_{lid}_{season}.json"
            if path.exists():
                fx = json.loads(path.read_text(encoding="utf-8"))["response"]
                ids += [f["fixture"]["id"] for f in fx if f["fixture"]["status"]["short"] in ("FT", "AET", "PEN")]
    return ids


def progress() -> tuple[int, int]:
    ids = fixture_ids()
    done = sum((OUT_DIR / "lineups" / f"{i}.json").exists() for i in ids)
    return done, len(ids)


def download() -> None:
    try:
        for season in FREE_SEASONS:
            for lid in LEAGUE_IDS.values():
                _fetch_json(OUT_DIR / f"fixtures_{lid}_{season}.json", "fixtures", league=lid, season=season)
                _fetch_json(OUT_DIR / f"injuries_{lid}_{season}.json", "injuries", league=lid, season=season)
            for cid in EUROPEAN_IDS.values():
                _fetch_json(OUT_DIR / f"europe_{cid}_{season}.json", "fixtures", league=cid, season=season)
        for i in fixture_ids():
            _fetch_json(OUT_DIR / "lineups" / f"{i}.json", "fixtures/lineups", fixture=i)
    except QuotaExhausted as exc:
        done, total = progress()
        print(f"Stopped for today ({exc}). Line-ups: {done}/{total}; "
              f"about {-(-(total - done) // (100 - RESERVE))} more day(s).")
        return
    done, total = progress()
    print(f"Download complete: line-ups for {done}/{total} fixtures.")


if __name__ == "__main__":
    command = sys.argv[1:]
    if command == ["check"]:
        check()
    elif command == ["download"]:
        download()
    elif command == ["progress"]:
        done, total = progress()
        print(f"Line-ups downloaded: {done}/{total}" if total else "Nothing downloaded yet.")
    else:
        print(__doc__)
