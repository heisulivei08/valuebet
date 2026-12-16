"""
Value bets Kevyt: joukkuetason ennustesovellus ilman maksullista API:a.
Kaikki data tulee football-data.co.uk:sta (ilmainen): tulokset, keltaiset ja punaiset kortit, tuleva ottelulista
(fixtures.csv) ja kirjojen kertoimet. Ei avainta, ei Secrets-asetuksia.
Sisältö: ottelulista, simulaatio, tasoitusvedot (+ vertailu kirjan Asian handicap -linjaan), kortit, 1X2 ja yli/alle vs kirjat.
Ei sisällä: kokoonpanoja, loukkaantumisia, pelaajamarkkinoita, Mestarien liigaa. Tuomari vain jos lähde antaa sen.
requirements.txt: streamlit>=1.37, pandas, numpy
"""
import difflib
import math
import re
import unicodedata
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

from simulation import simulate

st.set_page_config(page_title="Value bets", page_icon="📈", layout="centered")
st.markdown("""<style>
#MainMenu, footer {visibility:hidden;}
.block-container {padding:1rem 1rem 4rem; max-width:560px;}
h1 {font-size:1.5rem !important; font-weight:700;}
.meta {color:#7d8a99; font-size:.8rem; margin:-6px 0 8px;}
</style>""", unsafe_allow_html=True)

LEAGUES = {"Valioliiga": "E0", "La Liga": "SP1", "Serie A": "I1", "Bundesliiga": "D1", "Ligue 1": "F1"}
CL = "Mestarien liiga"
CL_ALIAS = {  # football-data.org -> football-data.co.uk
    "club atletico de madrid": "ath madrid", "internazionale milano": "inter", "fc internazionale milano": "inter",
    "paris saint germain": "paris sg", "bayer 04 leverkusen": "leverkusen", "fc bayern munchen": "bayern munich",
    "bayern munchen": "bayern munich", "borussia monchengladbach": "m'gladbach", "athletic club": "ath bilbao",
    "rc celta de vigo": "celta", "real sociedad de futbol": "sociedad", "rb leipzig": "rb leipzig", "ssc napoli": "napoli",
    "as monaco": "monaco", "olympique de marseille": "marseille", "olympique lyonnais": "lyon", "lille osc": "lille"}
FD = "https://www.football-data.co.uk"


# ---------- apurit (kopioitu pääsovelluksesta) ----------
ALIAS = {  # API-Football -> football-data.co.uk
    "manchester city": "man city", "manchester united": "man united", "wolverhampton wanderers": "wolves",
    "nottingham forest": "nott'm forest", "newcastle united": "newcastle", "tottenham hotspur": "tottenham",
    "west ham united": "west ham", "brighton and hove albion": "brighton", "leicester city": "leicester",
    "leeds united": "leeds",
    "athletic club": "ath bilbao", "atletico madrid": "ath madrid", "real betis": "betis", "celta vigo": "celta",
    "espanyol": "espanol", "real sociedad": "sociedad", "rayo vallecano": "vallecano", "deportivo alaves": "alaves",
    "real oviedo": "oviedo", "real valladolid": "valladolid",
    "ac milan": "milan", "as roma": "roma", "hellas verona": "verona",
    "bayern munchen": "bayern munich", "borussia dortmund": "dortmund", "eintracht frankfurt": "ein frankfurt",
    "bayer leverkusen": "leverkusen", "borussia monchengladbach": "m'gladbach", "fsv mainz 05": "mainz",
    "1. fc koln": "fc koln", "vfb stuttgart": "stuttgart", "1899 hoffenheim": "hoffenheim", "fc st. pauli": "st pauli",
    "sc freiburg": "freiburg", "1. fc union berlin": "union berlin", "fc augsburg": "augsburg",
    "1. fc heidenheim": "heidenheim", "vfl wolfsburg": "wolfsburg",
    "paris saint germain": "paris sg", "olympique lyonnais": "lyon", "olympique de marseille": "marseille",
    "as monaco": "monaco", "stade rennais": "rennes", "rc strasbourg": "strasbourg", "stade brestois 29": "brest"}


def asc(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def match_team(name, cands):
    raw = asc(name).strip()
    short = raw.replace(" fc", "").strip()
    cl = {asc(c): c for c in cands}
    for n in (ALIAS.get(raw), raw, ALIAS.get(short), short):
        if n and n in cl:
            return cl[n]
    m = difflib.get_close_matches(ALIAS.get(raw, short), list(cl), 1, 0.6)
    return cl[m[0]] if m else None


def pois_sf(lam, line):
    """P(X > line) Poisson-jakaumalle, kun linja on x.5."""
    k = int(math.floor(line))
    term = math.exp(-lam)
    cdf = term
    for i in range(1, k + 1):
        term *= lam / i
        cdf += term
    return min(1.0, max(0.0, 1.0 - cdf))


def card_table(home, away, ly_h, ly_a, lr_h, lr_a):
    rows = []

    def add(name, lam, lines):
        for L in lines:
            p = pois_sf(lam, L)
            rows.append({"Markkina": name, "Linja": f"{L:g}", "Yli": p, "Alle": 1 - p,
                         "Yli kerroin": 1 / p if p > 1e-9 else np.nan,
                         "Alle kerroin": 1 / (1 - p) if p < 1 - 1e-9 else np.nan})

    add("Keltaiset yhteensä", ly_h + ly_a, (1.5, 2.5, 3.5, 4.5, 5.5, 6.5))
    add("Kortit yhteensä (kelt.+pun.)", ly_h + ly_a + lr_h + lr_a, (2.5, 3.5, 4.5, 5.5, 6.5))
    add(f"{home} keltaiset", ly_h, (0.5, 1.5, 2.5, 3.5))
    add(f"{away} keltaiset", ly_a, (0.5, 1.5, 2.5, 3.5))
    return pd.DataFrame(rows)


def margin_factors(tm, home, away, k=6.0, bw=0.5, cap=5):
    """Maaliero-kertoimet joukkueiden omasta historiasta vastustajan tasolla painotettuna.
    Erikseen jokaiselle erolle 1, 2, 3, 4 ja 5+ (voitto tai tappio): kuinka usein joukkue voittaa juuri näin
    ja kuinka usein vastustaja häviää juuri näin, kun vastustajat ovat samantasoisia kuin tässä ottelussa.
    Palauttaa {ero: kerroin}, ero > 0 = kotivoitto, ero < 0 = vierasvoitto. Pieni otos vedetään kohti 1.0:aa."""
    d = tm.assign(gd=tm.xG - tm.xGA)
    has_opp = "opp" in d.columns
    names = d.team.unique()
    pw = d.groupby("team").gd.mean()
    league = d.gd.clip(-cap, cap).value_counts(normalize=True)
    if has_opp:
        d = d.assign(os=d.opp.map(pw).fillna(0.0))

    def rate(team, opp, m):
        # m > 0: joukkue voittaa erolla m, m < 0: häviää erolla |m|
        t, o = match_team(team, names), match_team(opp, names)
        x = d[d.team == t]
        base = float(league.get(m, 0.0))
        if base <= 0 or x.empty:
            return 1.0
        w = np.exp(-0.5 * ((x.os - pw.get(o, 0.0)) / bw) ** 2) if has_opp else pd.Series(1.0, index=x.index)
        hit = x.gd.clip(-cap, cap) == m
        n = w.sum()
        r = float((w * hit).sum() / max(n, 1e-9))
        return ((n * r + k * base) / (n + k)) / base

    f = {}
    for m in range(1, cap + 1):
        f[m] = float(np.clip((rate(home, away, m) * rate(away, home, -m)) ** 0.5, 0.6, 1.6))
        f[-m] = float(np.clip((rate(away, home, m) * rate(home, away, -m)) ** 0.5, 0.6, 1.6))
    return f


def adjust_sim(sim, mf, cap=5):
    """Painottaa simulaation tulosjakauman maaliero-kertoimilla ja laskee tulokset uudelleen samasta jakaumasta:
    tasoitukset, todennäköisimmät tulokset, yli/alle ja molemmat tekevät pysyvät keskenään johdonmukaisina.
    Kotivoiton, tasapelin ja vierasvoiton todennäköisyydet pysyvät simulaation mukaisina."""
    sc = sim.get("sc")
    if not sc or not mf:
        return sim
    g = {k: p * mf.get(max(-cap, min(cap, k[0] - k[1])), 1.0) for k, p in sc.items()}
    for cls in (lambda d: d > 0, lambda d: d == 0, lambda d: d < 0):
        old = sum(p for k, p in sc.items() if cls(k[0] - k[1]))
        new = sum(p for k, p in g.items() if cls(k[0] - k[1]))
        if new > 0:
            for k in g:
                if cls(k[0] - k[1]):
                    g[k] *= old / new
    out = dict(sim)
    gd = {}
    for (a, b), p in g.items():
        gd[a - b] = gd.get(a - b, 0.0) + p
    out["gd"] = gd
    out["sc"] = g
    out["ou"] = {f"Yli {l}": sum(p for (a, b), p in g.items() if a + b > l) for l in (1.5, 2.5, 3.5)}
    out["btts"] = sum(p for (a, b), p in g.items() if a > 0 and b > 0)
    out["goals"] = (sum(a * p for (a, b), p in g.items()), sum(b * p for (a, b), p in g.items()))
    out["scores"] = pd.Series({f"{a}-{b}": p for (a, b), p in sorted(g.items(), key=lambda kv: -kv[1])[:8]})
    return out


def gd_poisson(lh, la, kmax=12):
    """Varalla: maalieron jakauma riippumattomista Poisson-jakaumista (jos simulaatio ei palauta sitä)."""
    ph = [math.exp(-lh) * lh ** i / math.factorial(i) for i in range(kmax + 1)]
    pa = [math.exp(-la) * la ** i / math.factorial(i) for i in range(kmax + 1)]
    gd = {}
    for i, a in enumerate(ph):
        for j, b in enumerate(pa):
            gd[i - j] = gd.get(i - j, 0.0) + a * b
    s = sum(gd.values())
    return {k: v / s for k, v in gd.items()}


def handicap_table(gd, lines=(-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5)):
    """Tasoitusvedon oikeat kertoimet. Koti-tasoitus L: voitto jos maaliero + L > 0, palautus jos = 0.
    Oikea kerroin = (voitto + tappio) / voitto, koska palautus ei muuta odotusarvoa."""
    def fmt(x):
        return "0" if abs(x) < 1e-9 else f"{x:+g}"

    rows = []
    for L in lines:
        pw = sum(p for d, p in gd.items() if d + L > 1e-9)
        pl = sum(p for d, p in gd.items() if d + L < -1e-9)
        pp = max(0.0, 1.0 - pw - pl)
        rows.append({"Koti": fmt(L), "Koti kerroin": (pw + pl) / pw if pw > 1e-9 else np.nan,
                     "Vieras": fmt(-L), "Vieras kerroin": (pw + pl) / pl if pl > 1e-9 else np.nan,
                     "Palautus": pp})
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600)
def sim_cached(lh, la, rc):
    return simulate(lh, la, rc)


def show_sim(r, home, away):
    p = r["p"]
    c1, c2, c3 = st.columns(3)
    c1.metric(home, f"{p[0]:.0%}", f"oik. kerroin {1 / p[0]:.2f}", delta_color="off")
    c2.metric("Tasapeli", f"{p[1]:.0%}", f"{1 / p[1]:.2f}", delta_color="off")
    c3.metric(away, f"{p[2]:.0%}", f"{1 / p[2]:.2f}", delta_color="off")
    st.caption(f"Odotetut maalit {r['goals'][0]:.2f} – {r['goals'][1]:.2f} · molemmat tekevät {r['btts']:.0%} · "
               f"punainen kortti {r['red']:.0%} · ensimmäinen maali: koti {r['first'][0]:.0%}, vieras {r['first'][1]:.0%}, "
               f"ei maalia {r['first'][2]:.0%}")
    st.dataframe(pd.DataFrame({"Markkina": list(r["ou"]), "Tn": list(r["ou"].values()),
                               "Oikea kerroin": [1 / v for v in r["ou"].values()]})
                 .style.format({"Tn": "{:.0%}", "Oikea kerroin": "{:.2f}"}), hide_index=True, use_container_width=True)
    st.markdown("**Todennäköisimmät tulokset**")
    st.bar_chart(r["scores"])
    st.markdown("**Maalit jaksoittain**")
    st.bar_chart(r["timing"])
    st.markdown("**Pelinkulku: kuka johtaa ottelun aikana (minuutti)**")
    st.line_chart(r["lead"])


def team_lams(tm, home, away):
    """Kotiliigat: koti-/vierassuhde (viim. 10) + kauden keskiarvo, vastustajan puolustus huomioiden."""
    h, a = match_team(home, tm.team.unique()), match_team(away, tm.team.unique())
    lg = tm.xG.mean()

    def b(team, col, side):
        d = tm[tm.team == team]
        return 0.6 * d[d.h_a == side].tail(10)[col].mean() + 0.4 * d[col].mean()

    return b(h, "xG", "h") * b(a, "xGA", "a") / lg, b(a, "xG", "a") * b(h, "xGA", "h") / lg


def goals_table(tm, home, away):
    rows = []
    for name in (home, away):
        d = tm[tm.team == match_team(name, tm.team.unique())]
        for n in (5, 10):
            x = d.tail(n)
            rows.append({"Joukkue": name, "Otos": f"Viim. {n}", "Tehdyt": x.xG.mean(), "Päästetyt": x.xGA.mean()})
    return pd.DataFrame(rows)


# ---------- data ----------
def _num(s):
    return pd.to_numeric(s, errors="coerce")


@st.cache_data(ttl=6 * 3600)
def load_results(code, y0):
    """Kuluva ja edellinen kausi. Palauttaa ottelurivit (tulokset, kortit, tuomari jos sarake on)."""
    frames = []
    for y in (y0, y0 - 1):
        try:
            f = pd.read_csv(f"{FD}/mmz4281/{y % 100:02d}{(y + 1) % 100:02d}/{code}.csv", encoding="latin-1", on_bad_lines="skip")
            frames.append(f)
        except Exception:
            pass
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    df["FTHG"], df["FTAG"] = _num(df.get("FTHG")), _num(df.get("FTAG"))
    df = df.dropna(subset=["FTHG", "FTAG"])
    df["dtm"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.sort_values("dtm").reset_index(drop=True)


@st.cache_data(ttl=1800)
def load_fixtures():
    f = pd.read_csv(f"{FD}/fixtures.csv", encoding="latin-1", on_bad_lines="skip")
    f = f.dropna(subset=["HomeTeam", "AwayTeam"])
    f["dtm"] = pd.to_datetime(f["Date"], dayfirst=True, errors="coerce")
    return f.dropna(subset=["dtm"]).reset_index(drop=True)


def build_tm(df):
    """Joukkuekohtainen ottelulista: tehdyt/päästetyt maalit ja saadut keltaiset/punaiset omat ja vastustajan."""
    def side(h):
        a, b = ("Home", "Away") if h else ("Away", "Home")
        g = lambda c: _num(df.get(c, pd.Series(np.nan, index=df.index)))
        return pd.DataFrame(dict(
            team=df[f"{a}Team"], opp=df[f"{b}Team"], xG=g(f"FT{a[0]}G"), xGA=g(f"FT{b[0]}G"),
            y=g(f"{a[0]}Y"), ya=g(f"{b[0]}Y"), r=g(f"{a[0]}R"), ra=g(f"{b[0]}R"),
            date=df["dtm"].dt.strftime("%Y-%m-%d"), h_a="h" if h else "a"))
    return pd.concat([side(True), side(False)], ignore_index=True).sort_values("date").reset_index(drop=True)


def ref_factor(df, ref, k=8):
    """Tuomarin korttikerroin: tuomarin korttia per ottelu / liigan keskiarvo, pieni otos vedetään kohti 1.0:aa."""
    if not ref or "Referee" not in df.columns:
        return 1.0, 0
    d = df.assign(c=_num(df.get("HY")) + _num(df.get("AY")) + _num(df.get("HR")) + _num(df.get("AR"))).dropna(subset=["c"])
    x = d[d.Referee.astype(str).map(asc) == asc(ref)]
    if x.empty or d.c.mean() <= 0:
        return 1.0, 0
    n = len(x)
    return float(((n * x.c.mean() + k * d.c.mean()) / (n + k)) / d.c.mean()), n


def card_lams(tm, home, away, ref_c, k=8.0):
    """Odotetut keltaiset ja punaiset kummallekin: joukkueen saamat kortit x vastustajan aiheuttamat, liigan keskiarvoon suhteutettuna."""
    d = tm.dropna(subset=["y", "ya", "r", "ra"])
    names = d.team.unique()
    h, a = match_team(home, names), match_team(away, names)
    if h is None or a is None or d.empty:
        return None

    def b(team, col, side):
        x = d[d.team == team]
        n = len(x)
        lg = d[col].mean()
        v = 0.6 * x[x.h_a == side].tail(10)[col].mean() + 0.4 * x[col].mean() if n else lg
        v = lg if v != v else v
        return (n * v + k * lg) / (n + k)

    ly, lr = d.y.mean(), max(d.r.mean(), 1e-6)
    return (b(h, "y", "h") * b(a, "ya", "a") / ly * ref_c, b(a, "y", "a") * b(h, "ya", "h") / ly * ref_c,
            b(h, "r", "h") * b(a, "ra", "a") / lr * ref_c, b(a, "r", "a") * b(h, "ra", "h") / lr * ref_c)


def fit(m, iters=80, ridge=2.0):
    """Painotettu Poisson: log(lambda) = mu + hyökkäys[tekijä] - puolustus[vastustaja] + kotietu. Ridge vetää kohti keskiarvoa."""
    teams = pd.unique(pd.concat([m.home_id, m.away_id]))
    idx = {t: i for i, t in enumerate(teams)}
    hi, ai = m.home_id.map(idx).to_numpy(), m.away_id.map(idx).to_numpy()
    hg, ag, w = m.hg.to_numpy(float), m.ag.to_numpy(float), m.w.to_numpy(float)
    n = len(teams)
    att, dfn = np.zeros(n), np.zeros(n)
    mu, h = np.log((hg.sum() + ag.sum()) / (2 * len(m))), 0.1
    for _ in range(iters):
        lh, la = np.exp(mu + att[hi] - dfn[ai] + h), np.exp(mu + att[ai] - dfn[hi])
        mu += (w * (hg - lh)).sum() / (w * lh).sum() * 0.5 + (w * (ag - la)).sum() / (w * la).sum() * 0.5
        h += (w * (hg - lh)).sum() / (w * lh).sum() * 0.5
        lh, la = np.exp(mu + att[hi] - dfn[ai] + h), np.exp(mu + att[ai] - dfn[hi])
        g_att = np.bincount(hi, w * (hg - lh), n) + np.bincount(ai, w * (ag - la), n) - ridge * att
        s_att = np.bincount(hi, w * lh, n) + np.bincount(ai, w * la, n) + ridge
        g_dfn = -(np.bincount(hi, w * (ag - la), n) + np.bincount(ai, w * (hg - lh), n)) - ridge * dfn
        s_dfn = np.bincount(hi, w * la, n) + np.bincount(ai, w * lh, n) + ridge
        att += 0.7 * g_att / s_att
        dfn += 0.7 * g_dfn / s_dfn
        ma, md = att.mean(), dfn.mean()
        att, dfn, mu = att - ma, dfn - md, mu + ma - md
    cnt = pd.concat([m.home_id, m.away_id]).value_counts()
    return dict(mu=mu, h=h, att=dict(zip(teams, att)), dfn=dict(zip(teams, dfn)), n=cnt.to_dict())


@st.cache_data(ttl=3600, show_spinner="Haetaan Mestarien liigan otteluita ja sovitetaan voimaluvut...")
def cl_context(y0, token):
    """Mestarien liiga: ottelut football-data.org:n ilmaisesta rajapinnasta + viiden liigan kotiottelut football-data.co.uk:sta.
    Joukkueet yhdistetään kotiliigan nimiin, jolloin vastustajan taso tulee koko otteluverkosta (Poisson-malli, ridge, aikapaino)."""
    dom = pd.concat([load_results(c, y0) for c in LEAGUES.values()], ignore_index=True)
    names = list(pd.unique(pd.concat([dom.HomeTeam, dom.AwayTeam])))
    r = requests.get("https://api.football-data.org/v4/competitions/CL/matches", headers={"X-Auth-Token": token}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"football-data.org HTTP {r.status_code}: {r.text[:200]}")
    cache = {}

    def canon(n):
        if n not in cache:
            cache[n] = cl_name(n, names)
        return cache[n]

    rows = []
    for m in r.json().get("matches", []):
        ft = (m.get("score") or {}).get("fullTime") or {}
        t = pd.Timestamp(m["utcDate"]).tz_convert("Europe/Helsinki").tz_localize(None)
        rows.append(dict(HomeTeam=canon(m["homeTeam"].get("name") or ""), AwayTeam=canon(m["awayTeam"].get("name") or ""),
                         FTHG=ft.get("home"), FTAG=ft.get("away"), dtm=t, Time=f"{t:%H:%M}", status=m.get("status"),
                         rawh=m["homeTeam"].get("name"), rawa=m["awayTeam"].get("name")))
    cl = pd.DataFrame(rows)
    done = cl[(cl.status == "FINISHED") & cl.FTHG.notna() & cl.FTAG.notna()].copy()
    done["FTHG"], done["FTAG"] = done.FTHG.astype(float), done.FTAG.astype(float)
    cols = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "dtm", "HY", "AY", "HR", "AR"]
    comb = pd.concat([dom.reindex(columns=cols), done.reindex(columns=cols)], ignore_index=True).dropna(subset=["dtm"])
    comb = comb.sort_values("dtm").reset_index(drop=True)
    age = (pd.Timestamp.now() - comb.dtm).dt.days.clip(lower=0)
    m = pd.DataFrame(dict(home_id=comb.HomeTeam, away_id=comb.AwayTeam, hg=comb.FTHG, ag=comb.FTAG, w=0.5 ** (age / 240)))
    rat = fit(m)
    upc = cl[cl.status.isin(["SCHEDULED", "TIMED"])].copy()
    return comb, upc.reset_index(drop=True), rat, len(done)


def cl_name(n, names):
    """football-data.org-nimi -> kotiliigan CSV-nimi, jos joukkue on viidessä suuressa liigassa; muuten nimi sellaisenaan."""
    raw = re.sub(r"[-.]", " ", asc(n)).strip()
    raw = re.sub(r"\s+", " ", raw)
    stripped = re.sub(r"^(fc|ac|as|ssc|rc|afc) | (fc|cf|afc|sc|ac|bc|osc)$", "", raw).strip()
    lut = {asc(c): c for c in names}
    for k in (CL_ALIAS.get(raw), raw, CL_ALIAS.get(stripped), ALIAS.get(raw), ALIAS.get(stripped), stripped):
        if k and k in lut:
            return lut[k]
        if k and k in lut.values():
            return k
    near = difflib.get_close_matches(stripped, list(lut), 1, 0.85)
    if near:
        return lut[near[0]]
    # CSV-nimi on usein lyhennetty koko nimestä (esim. "Santander"): hyväksytään, jos se on tasan yksi sana-osuma nimessä
    words = set(raw.split())
    hits = [c for k, c in lut.items() if len(k) >= 4 and set(k.split()) <= words]
    return hits[0] if len(hits) == 1 else n


ORG = {"E0": "PL", "SP1": "PD", "I1": "SA", "D1": "BL1", "F1": "FL1"}


@st.cache_data(ttl=1800)
def org_fixtures(code, token, names):
    """Tuleva ottelulista football-data.org:sta (täysi aikataulu). Joukkueet muunnetaan football-data.co.uk-nimiin."""
    r = requests.get(f"https://api.football-data.org/v4/competitions/{ORG[code]}/matches",
                     headers={"X-Auth-Token": token}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"football-data.org HTTP {r.status_code}: {r.text[:200]}")
    rows = []
    for m in r.json().get("matches", []):
        if m.get("status") not in ("SCHEDULED", "TIMED"):
            continue
        t = pd.Timestamp(m["utcDate"]).tz_convert("Europe/Helsinki").tz_localize(None)
        rows.append(dict(HomeTeam=cl_name(m["homeTeam"].get("name") or "", names), AwayTeam=cl_name(m["awayTeam"].get("name") or "", names),
                         dtm=t, Time=f"{t:%H:%M}"))
    return pd.DataFrame(rows, columns=["HomeTeam", "AwayTeam", "dtm", "Time"])


def with_odds(org, csv, code):
    """Liittää football-data.co.uk:n kertoimet (ja tuomarin, jos annettu) aikataulun otteluihin, kun joukkueet ja päivä täsmäävät."""
    out = []
    for _, r in org.iterrows():
        d = r.to_dict()
        d["Div"] = code
        c = csv[(csv.HomeTeam == r.HomeTeam) & (csv.AwayTeam == r.AwayTeam) & ((csv.dtm - r.dtm.normalize()).abs() <= pd.Timedelta(days=1))] \
            if len(csv) else csv
        if len(c):
            for k, v in c.iloc[0].items():
                if k not in ("HomeTeam", "AwayTeam", "dtm", "Time", "Date"):
                    d[k] = v
        out.append(d)
    return pd.DataFrame(out)


# ---------- kirjojen kertoimet ----------
def first_cols(row, groups):
    """Palauttaa (kirjan nimi, kertoimet) ensimmäisestä ryhmästä, jonka kaikki sarakkeet ovat olemassa ja kelvollisia."""
    for label, g in groups:
        try:
            v = [float(row[c]) for c in g]
        except Exception:
            continue
        if all(x == x and x > 1 for x in v):
            return label, v
    return None, None


def ah_profit(gd, line, odds):
    """Asian handicap -kotivedon odotettu voitto yksikköpanoksella (tasoitus line, desimaalikerroin odds). Neljänneslinjat jaetaan kahtia."""
    def one(L):
        win = sum(p for d, p in gd.items() if d + L > 1e-9)
        lose = sum(p for d, p in gd.items() if d + L < -1e-9)
        return win * (odds - 1) - lose
    if round(line * 4) % 2 == 0:
        return one(line)
    return 0.5 * (one(line - 0.25) + one(line + 0.25))


def fmt_line(x):
    return "0" if abs(x) < 1e-9 else f"{x:+g}"


# ---------- UI ----------
st.title("Value bets")
st.caption("Kevyt versio: joukkuetaso, ilmainen data (football-data.co.uk).")
league = st.selectbox("Liiga", list(LEAGUES) + [CL], label_visibility="collapsed")
is_cl = league == CL
today = date.today()
y0 = today.year if today.month >= 7 else today.year - 1
rat, n_cl = None, 0

token = ""
try:
    token = st.secrets["FOOTBALL_DATA_ORG_KEY"]
except Exception:
    token = ""
if is_cl and not token:
    st.info("Mestarien liigan ottelut haetaan football-data.org:n ilmaisesta rajapinnasta. Rekisteröidy ilmaiseksi "
            "osoitteessa football-data.org/client/register, kopioi API-token sähköpostista ja lisää se Streamlitin "
            "Secrets-asetuksiin: FOOTBALL_DATA_ORG_KEY = \"tokenisi\". Käynnistä sovellus uudelleen.")
    st.stop()

try:
    if is_cl:
        res, fxl_all, rat, n_cl = cl_context(y0, token)
    else:
        code = LEAGUES[league]
        res = load_results(code, y0)
        csv_fx = load_fixtures()
        fxl_all = csv_fx
        if token:
            # täysi aikataulu football-data.org:sta; kertoimet liitetään football-data.co.uk:n listasta
            nm = tuple(pd.unique(pd.concat([res.HomeTeam, res.AwayTeam])))
            fxl_all = with_odds(org_fixtures(code, token, nm), csv_fx, code)
except Exception as e:
    st.error(f"Datan haku epäonnistui: {type(e).__name__}: {e}")
    st.stop()
if res.empty:
    st.error("Tuloksia ei saatu haettua.")
    st.stop()

if is_cl:
    fxl = fxl_all[(fxl_all.dtm.dt.date >= today) & (fxl_all.dtm.dt.date <= today + timedelta(days=7))] if len(fxl_all) else fxl_all
else:
    fxl = fxl_all[(fxl_all.get("Div") == code) & (fxl_all["dtm"].dt.date >= today) & (fxl_all["dtm"].dt.date <= today + timedelta(days=7))] \
        if "Div" in fxl_all.columns else fxl_all.iloc[0:0]
if fxl.empty:
    src = "football-data.org (token käytössä)" if (token and not is_cl and "Time" in fxl_all.columns and "Date" not in fxl_all.columns) else \
        ("football-data.org" if is_cl else "football-data.co.uk fixtures.csv (ei tokenia tai token ei ollut käytössä)")
    sub = fxl_all[fxl_all.get("Div") == code] if (not is_cl and "Div" in fxl_all.columns) else fxl_all
    first = f"{sub.dtm.min():%d.%m.%Y}" if len(sub) else "-"
    st.info(f"Ei otteluita seuraavan 7 päivän aikana tässä sarjassa. Lähde: {src}. Tulevia otteluita lähteessä yhteensä "
            f"{len(sub)}, ensimmäinen {first}. Tänään on {today:%d.%m.%Y}. "
            "Mestarien liigassa on taukoja; liigoissa tokenin puuttuessa lista on lyhyt.")
    st.stop()

fxl = fxl.sort_values("dtm").reset_index(drop=True)
labels = [f"{r.dtm:%a %d.%m.} {str(r.get('Time', '')) if str(r.get('Time', '')) != 'nan' else ''} · {r.HomeTeam} – {r.AwayTeam}"
          for _, r in fxl.iterrows()]
row = fxl.iloc[labels.index(st.selectbox("Ottelu", labels, label_visibility="collapsed"))]
home, away = row.HomeTeam, row.AwayTeam
st.header(f"{home} – {away}")

tm = build_tm(res)
ref = row.get("Referee") if ("Referee" in fxl.columns and not is_cl) else None
ref = ref if isinstance(ref, str) and ref.strip() else None
ref_c, n_ref = ref_factor(res, ref)
meta = f"{league} · {row.dtm:%d.%m.%Y}"
meta += f" · tuomari {ref} (korttikerroin {ref_c:.2f}, otos {n_ref})" if ref else " · tuomaria ei tiedossa (kerroin 1.00)"
if is_cl:
    meta += f" · voimaluvut {len(res)} ottelusta (Mestarien liigan pelatut: {n_cl})"
st.markdown(f"<div class='meta'>{meta}</div>", unsafe_allow_html=True)

try:
    if is_cl:
        lh = float(np.exp(rat["mu"] + rat["att"].get(home, 0.0) - rat["dfn"].get(away, 0.0) + rat["h"]))
        la = float(np.exp(rat["mu"] + rat["att"].get(away, 0.0) - rat["dfn"].get(home, 0.0)))
        if home not in rat["att"] or away not in rat["att"]:
            raise KeyError("joukkue puuttuu otteluverkosta")
    else:
        lh, la = team_lams(tm, home, away)
except Exception as e:
    st.error(f"Joukkueen nimeä ei voitu yhdistää tuloksiin: {type(e).__name__}: {e}")
    st.stop()
if not (lh == lh and la == la):
    known = list(pd.unique(pd.concat([res.HomeTeam, res.AwayTeam])))
    miss = [t for t in (home, away) if t not in known]
    if miss:
        st.error("Joukkuetta ei löytynyt tulosdatasta: " + ", ".join(miss) + ". Lähetä nimi minulle, niin lisään sen. "
                 "Tulosdatan nimet: " + ", ".join(sorted(known)))
    else:
        st.error("Maaliodotuksia ei voitu laskea (liian vähän otteluita).")
    st.stop()

sim = sim_cached(lh, la, ref_c)
mf = None
try:
    mf = margin_factors(tm, home, away)
    sim = adjust_sim(sim, mf)
except Exception:
    pass
gd = sim.get("gd") or gd_poisson(lh, la)

with st.expander(f"Simulaatio (20 000 ottelua) · odotetut maalit {lh:.2f} – {la:.2f}", expanded=True):
    show_sim(sim, home, away)

with st.expander("Tasoitusvedot (oikeat kertoimet)", expanded=True):
    if mf:
        st.caption(f"Maaliero-kertoimet (joukkueiden oma historia samantasoisia vastustajia vastaan), {home} voittaa: " +
                   ", ".join(f"{m}{'+' if m == 5 else ''} maalia {mf[m]:.2f}" for m in range(1, 6)) +
                   f" · {away} voittaa: " + ", ".join(f"{m}{'+' if m == 5 else ''} maalia {mf[-m]:.2f}" for m in range(1, 6)) +
                   ". Kerroin siirtää todennäköisyyttä maalierojen välillä, 1X2 pysyy ennallaan.")
    st.dataframe(handicap_table(gd).style.format(
        {"Koti kerroin": "{:.2f}", "Vieras kerroin": "{:.2f}", "Palautus": "{:.0%}"}, na_rep="-"),
        hide_index=True, use_container_width=True)
    st.caption(f"Koti = {home}, Vieras = {away}. Tasoitus -1.5 = joukkue antaa 1.5 maalia. Kokonaisella tasoituksella "
               "tasapelin tapauksessa panos palautuu, ja kerroin on laskettu ilman palautusta.")

with st.expander("Kirjojen kertoimet ja EV"):
    if is_cl:
        st.info("Mestarien liigan kertoimia ei ole ilmaisessa lähteessä. Käytä yllä olevia oikeita kertoimia ja vertaa niitä kirjaan käsin.")
    p = sim["p"]
    rows = []
    nm, v = first_cols(row, [("Pinnacle", ("PSH", "PSD", "PSA")), ("Bet365", ("B365H", "B365D", "B365A")), ("Keskiarvo", ("AvgH", "AvgD", "AvgA")), ("Paras", ("MaxH", "MaxD", "MaxA"))])
    if v:
        for lab, pp, o in zip((home, "Tasapeli", away), p, v):
            rows.append({"Markkina": "1X2", "Valinta": lab, "Oma tn": pp, "Kirjan kerroin": o, "EV": pp * o - 1, "Kirja": nm})
    nm, v = first_cols(row, [("Pinnacle", ("P>2.5", "P<2.5")), ("Bet365", ("B365>2.5", "B365<2.5")), ("Keskiarvo", ("Avg>2.5", "Avg<2.5")), ("Paras", ("Max>2.5", "Max<2.5"))])
    if v:
        po = sim["ou"]["Yli 2.5"]
        for lab, pp, o in (("Yli 2.5", po, v[0]), ("Alle 2.5", 1 - po, v[1])):
            rows.append({"Markkina": "Kokonaismaalit", "Valinta": lab, "Oma tn": pp, "Kirjan kerroin": o, "EV": pp * o - 1, "Kirja": nm})
    try:
        L = float(row["AHh"])
        nm, v = first_cols(row, [("Pinnacle", ("PAHH", "PAHA")), ("Bet365", ("B365AHH", "B365AHA")), ("Keskiarvo", ("AvgAHH", "AvgAHA")), ("Paras", ("MaxAHH", "MaxAHA"))])
        if v and L == L:
            gd_a = {-d: q for d, q in gd.items()}
            rows.append({"Markkina": "Tasoitus", "Valinta": f"{home} {fmt_line(L)}", "Oma tn": np.nan, "Kirjan kerroin": v[0],
                         "EV": ah_profit(gd, L, v[0]), "Kirja": nm})
            rows.append({"Markkina": "Tasoitus", "Valinta": f"{away} {fmt_line(-L)}", "Oma tn": np.nan, "Kirjan kerroin": v[1],
                         "EV": ah_profit(gd_a, -L, v[1]), "Kirja": nm})
    except Exception:
        pass
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"Oma tn": "{:.0%}", "Kirjan kerroin": "{:.2f}", "EV": "{:+.1%}"}, na_rep="-")
                     .map(lambda x: "background-color:#14532d;color:#22c55e" if isinstance(x, float) and x > 0 else "", subset=["EV"]),
                     hide_index=True, use_container_width=True)
        st.caption("Kertoimet tulevat football-data.co.uk:n ottelulistasta (Pinnacle, jos saatavilla, muuten Bet365 tai keskiarvo). "
                   "EV on odotettu voitto yhden yksikön panoksella. Tasoitusrivillä EV huomioi palautuksen ja neljännesvedot.")
    else:
        st.info("Lähteessä ei ole kertoimia tälle ottelulle.")

with st.expander("Kortit (keltaiset ja kaikki kortit)"):
    cl = card_lams(tm, home, away, ref_c)
    if cl is None:
        st.info("Korttitietoja ei löytynyt joukkueille.")
    else:
        ly_h, ly_a, lr_h, lr_a = cl
        c1, c2, c3 = st.columns(3)
        c1.metric(f"{home} keltaiset", f"{ly_h:.2f}")
        c2.metric(f"{away} keltaiset", f"{ly_a:.2f}")
        c3.metric("Kortit yhteensä", f"{ly_h + ly_a + lr_h + lr_a:.2f}")
        st.dataframe(card_table(home, away, ly_h, ly_a, lr_h, lr_a).style.format(
            {"Yli": "{:.0%}", "Alle": "{:.0%}", "Yli kerroin": "{:.2f}", "Alle kerroin": "{:.2f}"}, na_rep="-"),
            hide_index=True, use_container_width=True)
        st.caption("Joukkueen saamat kortit kerrottuna vastustajan aiheuttamilla korteilla, liigan keskiarvoon suhteutettuna"
                   + (", ja tuomarin korttikertoimella. " if ref else ". Tuomari ei ole tiedossa, joten kerroin on 1.00. ")
                   + "Kortit oletetaan Poisson-jakautuneiksi: ääripäät voivat olla hieman aliarvioituja.")

with st.expander("Joukkueiden muoto"):
    st.dataframe(goals_table(tm, home, away).style.format({"Tehdyt": "{:.2f}", "Päästetyt": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
