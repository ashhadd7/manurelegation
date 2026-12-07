"""Relegation forecast. Run with:  python simulate.py
Needs the environment variable FOOTBALL_DATA_KEY (your football-data.org token).
Writes site/data.json. If anything fails it exits with an error and leaves the old file untouched."""
import os, sys, json, time
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import PoissonRegressor

CURRENT = "2627"
HISTORY = ["1011", "1112", "1213", "1314", "1415", "1516", "1617", "1718", "1819",
           "1920", "2021", "2122", "2223", "2324", "2425", "2526"]
API = "https://api.football-data.org/v4/competitions/PL/matches"
NSIM = 10000

NAME = {"Arsenal FC": "Arsenal", "Manchester City FC": "Man City", "Liverpool FC": "Liverpool",
        "AFC Bournemouth": "Bournemouth", "Brighton & Hove Albion FC": "Brighton", "Brentford FC": "Brentford",
        "Aston Villa FC": "Aston Villa", "Leeds United FC": "Leeds", "Newcastle United FC": "Newcastle",
        "Chelsea FC": "Chelsea", "Hull City AFC": "Hull", "Manchester United FC": "Man United",
        "Everton FC": "Everton", "Nottingham Forest FC": "Nott'm Forest", "Fulham FC": "Fulham",
        "Tottenham Hotspur FC": "Tottenham", "Sunderland AFC": "Sunderland", "Crystal Palace FC": "Crystal Palace",
        "Coventry City FC": "Coventry", "Ipswich Town FC": "Ipswich"}


def load_history():
    frames = []
    for s in HISTORY:
        d = pd.read_csv(f"https://www.football-data.co.uk/mmz4281/{s}/E0.csv")
        d = d.reindex(columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
        d = d.dropna(subset=["HomeTeam", "FTHG"])
        d["Season"] = s
        frames.append(d)
    h = pd.concat(frames, ignore_index=True)
    h["Date"] = pd.to_datetime(h["Date"], dayfirst=True, format="mixed")
    return h


def load_live():
    hdr = {"X-Auth-Token": os.environ["FOOTBALL_DATA_KEY"]}
    r = requests.get(API, headers=hdr, timeout=30)
    if r.status_code == 429:  # rate limited: wait for the counter to reset, retry once
        time.sleep(int(r.headers.get("X-RequestCounter-Reset", 60)) + 1)
        r = requests.get(API, headers=hdr, timeout=30)
    r.raise_for_status()
    rows = []
    for m in r.json()["matches"]:
        if m["status"] != "FINISHED":
            continue
        ft = m["score"]["fullTime"]
        rows.append(dict(Date=pd.to_datetime(m["utcDate"]).tz_localize(None).normalize(),
                         HomeTeam=NAME.get(m["homeTeam"]["name"], m["homeTeam"]["name"]),
                         AwayTeam=NAME.get(m["awayTeam"]["name"], m["awayTeam"]["name"]),
                         FTHG=ft["home"], FTAG=ft["away"], Season=CURRENT))
    live = pd.DataFrame(rows)
    if live.empty:
        sys.exit("API returned no finished matches")
    live["FTR"] = np.where(live.FTHG > live.FTAG, "H", np.where(live.FTHG == live.FTAG, "D", "A"))
    unknown = (set(live.HomeTeam) | set(live.AwayTeam)) - set(NAME.values())
    if unknown:
        sys.exit(f"Unmapped team names (add them to NAME): {unknown}")
    return live


def run_elo(df, k=15, home_adv=60, carry=0.9, new_team=1400, base=1500):
    """Rating of every team BEFORE each match, plus final ratings."""
    ratings, prev_season, first = {}, None, df.Season.iloc[0]
    pre_h, pre_a = [], []
    for r in df.itertuples():
        if r.Season != prev_season:  # new season: pull ratings 10% toward average
            for t in ratings:
                ratings[t] = base + carry * (ratings[t] - base)
            prev_season = r.Season
        for t in (r.HomeTeam, r.AwayTeam):
            if t not in ratings:
                ratings[t] = base if r.Season == first else new_team
        rh, ra = ratings[r.HomeTeam], ratings[r.AwayTeam]
        pre_h.append(rh); pre_a.append(ra)
        exp_h = 1 / (1 + 10 ** (-(rh + home_adv - ra) / 400))
        actual = {"H": 1.0, "D": 0.5, "A": 0.0}[r.FTR]
        mult = 1 + 0.5 * np.log(max(abs(r.FTHG - r.FTAG), 1))
        delta = k * mult * (actual - exp_h)
        ratings[r.HomeTeam] += delta
        ratings[r.AwayTeam] -= delta
    out = df.copy()
    out["EloH"], out["EloA"] = pre_h, pre_a
    return out, ratings


def standings(df, idx):
    pts, gd = np.zeros(len(idx)), np.zeros(len(idx))
    for r in df.itertuples():
        i, j = idx[r.HomeTeam], idx[r.AwayTeam]
        pts[i] += 3 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 0
        pts[j] += 3 if r.FTAG > r.FTHG else 1 if r.FTHG == r.FTAG else 0
        gd[i] += r.FTHG - r.FTAG; gd[j] += r.FTAG - r.FTHG
    return pts, gd


def main():
    live = load_live()
    full = pd.concat([load_history(), live], ignore_index=True)
    full = full.sort_values("Date", kind="stable").reset_index(drop=True)
    rated, final = run_elo(full)

    teams = sorted(set(live.HomeTeam) | set(live.AwayTeam))
    if len(teams) != 20:
        sys.exit(f"Expected 20 teams, found {len(teams)}")
    idx = {t: i for i, t in enumerate(teams)}
    played = set(zip(live.HomeTeam, live.AwayTeam))
    remaining = [(h, a) for h in teams for a in teams if h != a and (h, a) not in played]

    # expected goals from the rating gap, learned from all past matches
    d = ((rated.EloH - rated.EloA) / 100).values.reshape(-1, 1)
    mh = PoissonRegressor(alpha=0).fit(d, rated.FTHG)
    ma = PoissonRegressor(alpha=0).fit(-d, rated.FTAG)

    rng = np.random.default_rng(len(live))  # same data -> same answer, so the file only changes when results change
    pts0, gd0 = standings(live, idx)
    P = np.tile(pts0[:, None], (1, NSIM)); G = np.tile(gd0[:, None], (1, NSIM))
    for h, a in remaining:
        x = np.array([[(final[h] - final[a]) / 100]])
        hg, ag = rng.poisson(mh.predict(x)[0], NSIM), rng.poisson(ma.predict(-x)[0], NSIM)
        i, j = idx[h], idx[a]
        P[i] += 3 * (hg > ag) + (hg == ag); P[j] += 3 * (ag > hg) + (hg == ag)
        G[i] += hg - ag; G[j] += ag - hg
    score = P + G / 1000 + rng.random(P.shape) * 1e-4      # points, then goal difference
    p_rel = (score.argsort(axis=0).argsort(axis=0) < 3).mean(axis=1)

    played_n = {t: int(((live.HomeTeam == t) | (live.AwayTeam == t)).sum()) for t in teams}
    rows = sorted(({"name": t, "played": played_n[t], "pts": int(pts0[idx[t]]), "gd": int(gd0[idx[t]]),
                    "relegation_pct": round(float(p_rel[idx[t]]) * 100, 1)} for t in teams),
                  key=lambda r: -r["relegation_pct"])
    out = {"updated": str(live.Date.max().date()), "simulations": NSIM,
           "man_united": next(r["relegation_pct"] for r in rows if r["name"] == "Man United"),
           "teams": rows}
    os.makedirs("site", exist_ok=True)
    with open("site/data.json", "w") as f:
        json.dump(out, f, indent=1)
    print("Man United relegation chance:", out["man_united"], "%  (results to", out["updated"] + ")")


if __name__ == "__main__":
    main()
