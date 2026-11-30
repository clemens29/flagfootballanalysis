"""
play_detector.py
----------------
Spielzug-Segmentierung (Defense) aus 1-Hz-Garmin-GPS-Daten.

Idee (Defense-Perspektive):
    Vor dem Snap steht man in Position – die Uhr meldet ~0 m/s.
    Mit dem Snap folgt ein Antritt (3-Yard-Drop, dann Break in eine Richtung).
    Nach dem Spielzug wird zurück zum Huddle/zur Position gegangen (~1 m/s).
    An der Seitenlinie (Pause, Wechsel) gibt es lange Phasen ohne Antritt.

Erkennung je Session, nur im Gametime-Fenster (letzte GAME_MIN Minuten):
    A  „Still → Bewegung“: Stillstand ≥ MIN_STILL_S s (v < STILL_V), danach
       innerhalb RISE_WIN_S s ein Peak ≥ PEAK_MIN.
    B  „Antritt aus dem Gehen“: Peak ≥ BURST_PEAK, der in ≤ BURST_BACK s um
       ≥ BURST_RISE gegenüber dem letzten Minimum ansteigt (falls die Aufstellung
       nicht ganz still war – die Uhr glättet den Speed über 2–4 s).
    Kandidaten werden bewertet (Peak + Stillstand davor), dann per
    Non-Maximum-Suppression auf ≥ MIN_GAP_S s Abstand reduziert.
    Ende: Speed fällt unter min(0.6 · Peak, 1.3 m/s) oder nach MAX_DUR_S s.

Routen-Normierung:
    Jeder Spielzug wird um den Snap-Punkt so gedreht, dass die erste
    Bewegung (die ersten ~2 m = Drop) nach hinten zeigt. Sicht: Verteidiger
    schaut Richtung Line of Scrimmage (oben), rechts = rechts aus seiner Sicht.
    Annahme: Der erste Schritt ist immer ein Drop. Ein Rush/Blitz nach vorne
    lässt sich ohne Kenntnis der Line of Scrimmage nicht unterscheiden.

Verwendung:
    python src/play_detector.py                         # data/trainingMonarchs/
    python src/play_detector.py data/trainingMonarchs/26-11-05.fit

Ausgabe:
    output/plays.html               interaktive Übersicht aller Spielzüge
    output/plays/plays_<session>.csv  Kennzahlen je Spielzug
"""

import os
import sys
import glob
import json
import io
import contextlib
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_fit  # noqa: E402

# ============================================================
# PARAMETER
# ============================================================
GAME_MIN = 60          # Gametime = letzte X Minuten der Aufzeichnung
STILL_V = 0.3          # m/s, darunter = „steht“ (Uhr meldet dann meist 0)
MIN_STILL_S = 3        # Mindest-Stillstand vor dem Snap (Typ A)
RISE_WIN_S = 8         # Peak muss so schnell nach dem Stillstand kommen
PEAK_MIN = 1.6         # m/s, Mindest-Peak nach Stillstand (Typ A)
BURST_PEAK = 1.9       # m/s, Mindest-Peak für Antritt aus dem Gehen (Typ B)
BURST_RISE = 1.2       # m/s, Anstieg gegenüber Minimum davor (Typ B)
BURST_BACK = 6         # s, Suchfenster für das Minimum vor dem Peak (Typ B)
PATH_MIN = 5.0         # m, Mindest-Laufweg eines Spielzugs
MAX_DUR_S = 14         # s, maximale Spielzugdauer (Sicherheitsgrenze, greift selten)
REL_FACTOR = 0.8       # Ende-Regel „relativ“: Ende bei Speed < REL_FACTOR · Peak
END_MODE = "relativ"   # Ende-Regel: "fest" | "relativ" | "abbremsung" | "adaptiv" (siehe _end_of_play)
END_LAG_S = 1          # s, die Uhr glättet den Speed → Ende um so viel vorziehen
#  Gewählt per src/end_rules.py gegen echte NFL-Play-Enden (docs/validierung.md)
MIN_GAP_S = 20         # s, Mindestabstand zwischen zwei Snaps
PAUSE_MIN_S = 150      # s ohne Spielzug = Pause / Seitenlinie
DROP_REF_M = 2.0       # m, Strecke, aus der die Drop-Richtung bestimmt wird
BREAK_DEG = 45         # Richtungsänderung, ab der ein Break zählt

ROUTE_COLORS = {
    "Drop tief (gerade)": "#5ec8ff",
    "Drop + Break links": "#ffd23f",
    "Drop + Break rechts": "#ff6a13",
    "Drop + nach vorne": "#c792ff",
    "Drop tief, versetzt links": "#7ee08a",
    "Drop tief, versetzt rechts": "#2fd3c3",
    "Kurz / Position gehalten": "#b8c2bb",
    "Langer Sprint (evtl. Drill)": "#ff5c8a",
    "Go / gerade tief": "#5ec8ff",
    "Stem + Break links": "#ffd23f",
    "Stem + Break rechts": "#ff6a13",
    "Stem + diagonal tief links": "#7ee08a",
    "Stem + diagonal tief rechts": "#2fd3c3",
    "Stem + zurück (Hitch/Comeback)": "#c792ff"
}

# Stabilitätswert: Monte Carlo über alle Erkennungs-Parameter (siehe stability_scores)
STAB_N = 200           # Durchläufe
STAB_RANGE = 0.20      # jeder Parameter zufällig ±20 %
STAB_MATCH_S = 3       # gleicher Spielzug, wenn Snaps ≤ 3 s auseinander
STAB_ROBUST = 0.90     # ab hier gilt ein Spielzug als „stabil“
STAB_PARAMS = ["STILL_V", "MIN_STILL_S", "RISE_WIN_S", "PEAK_MIN", "BURST_PEAK",
               "BURST_RISE", "BURST_BACK", "PATH_MIN", "MAX_DUR_S", "MIN_GAP_S"]
STAB_INT = {"MIN_STILL_S", "RISE_WIN_S", "BURST_BACK", "MAX_DUR_S", "MIN_GAP_S"}

FIELD = {"lat": 51.07610, "lon": 13.74165, "angle_deg": 91.2}   # Monarchs-Platz
ROLES = {"26-10-15": "Defense", "26-10-22": "Offense", "26-10-29": "Defense", "26-11-05": "Defense"}
M_LAT, M_LON = 110_540.0, 111_320.0

ROUTE_TYPES = [
    "Drop tief (gerade)",
    "Drop + Break links", "Drop + Break rechts",
    "Drop + nach vorne",
    "Drop tief, versetzt links", "Drop tief, versetzt rechts",
    "Kurz / Position gehalten",
    "Langer Sprint (evtl. Drill)",
    # Offense
    "Go / gerade tief",
    "Stem + Break links", "Stem + Break rechts",
    "Stem + diagonal tief links", "Stem + diagonal tief rechts",
    "Stem + zurück (Hitch/Comeback)",
]


# ============================================================
# LADEN & AUFBEREITEN
# ============================================================
def load_session(path, game_min=GAME_MIN):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = load_fit(path)
    df = df[df.timestamp >= df.timestamp.max() - pd.Timedelta(minutes=game_min)]
    df = df.reset_index(drop=True)
    for c in ("lat", "lon"):
        df[c] = df[c].interpolate(limit_direction="both")
    # lokale Meter (x Ost, y Nord) relativ zum Platzmittelpunkt
    x = (df.lon - FIELD["lon"]) * np.cos(np.radians(FIELD["lat"])) * M_LON
    y = (df.lat - FIELD["lat"]) * M_LAT
    df["x"] = x.rolling(3, center=True, min_periods=1).mean()
    df["y"] = y.rolling(3, center=True, min_periods=1).mean()
    # Feldkoordinaten: u = Längsachse, w = Querachse (rechtshändig)
    a = np.radians(FIELD["angle_deg"])
    df["u"] = df.x * np.cos(a) + df.y * np.sin(a)
    df["w"] = -df.x * np.sin(a) + df.y * np.cos(a)
    df["t"] = (df.timestamp - df.timestamp.iloc[0]).dt.total_seconds()
    return df


# ============================================================
# ERKENNUNG
# ============================================================
def _end_of_play(v, s, p, mode=None, walk=1.0):
    """Ende des Spielzugs ab dem Peak p suchen.
    fest       – Speed < min(0.6 · Peak, 1,3 m/s)               (ursprüngliche Regel)
    relativ    – Speed < REL_FACTOR · Peak
    abbremsung – Abbremsen ist vorbei: Speed < 0.8 · Peak und sinkt
                 nicht mehr deutlich (nächster Wert > aktueller − 0,15 m/s)
    adaptiv    – Speed ≤ persönliches Rückweg-Tempo der Session + 0,4 m/s
                 (und < 0.8 · Peak)"""
    mode = mode or END_MODE
    n, pk, e = len(v), v[p], p
    while e < n - 1 and e - s < MAX_DUR_S:
        e += 1
        if v[e] > pk:
            pk = v[e]
            continue
        if mode == "fest":
            if v[e] < min(0.6 * pk, 1.3):
                break
        elif mode == "relativ":
            if v[e] < REL_FACTOR * pk:
                break
        elif mode == "abbremsung":
            nxt = v[e + 1] if e + 1 < n else v[e]
            if v[e] < 0.8 * pk and nxt > v[e] - 0.15:
                break
        elif mode == "adaptiv":
            if v[e] < 0.8 * pk and v[e] <= walk + 0.4:
                break
    else:
        return e                       # Obergrenze erreicht
    return max(p, e - END_LAG_S)


def walk_speed(v):
    """Typisches Tempo zwischen den Spielzügen (Gehen/Traben): Median der
    Geschwindigkeiten zwischen Stillstand und 2,5 m/s."""
    m = (v >= STILL_V) & (v < 2.5)
    return float(np.median(v[m])) if m.any() else 1.0


def detect_plays(df):
    v = df.speed_raw.to_numpy()
    X, Y = df.x.to_numpy(), df.y.to_numpy()
    n = len(v)
    still = v < STILL_V

    def still_run_ending_at(i):
        if not still[i]:
            return 0
        k = i
        while k > 0 and still[k - 1]:
            k -= 1
        return i - k + 1

    cand = []
    # A: Stillstand → Bewegung
    for i in range(1, n - 2):
        if still[i] and not still[i + 1]:
            run = still_run_ending_at(i)
            if run >= MIN_STILL_S:
                win = v[i + 1:i + 1 + RISE_WIN_S]
                if len(win) and win.max() >= PEAK_MIN:
                    cand.append((i, i + 1 + int(np.argmax(win)), "A", run))
    # B: Antritt aus langsamer Bewegung
    for p in range(BURST_BACK, n - 1):
        if v[p] >= BURST_PEAK and v[p] >= v[p - 1] and v[p] > v[p + 1]:
            seg = v[p - BURST_BACK:p]
            mn = seg.min()
            s = p - BURST_BACK + int(np.where(seg == mn)[0][-1])
            if v[p] - mn >= BURST_RISE:
                cand.append((s, p, "B", still_run_ending_at(s)))

    walk = walk_speed(v)
    scored = []
    for s, p, typ, st in cand:
        e = _end_of_play(v, s, p, walk=walk)
        # Ob es ein Spielzug ist, entscheidet weiter das großzügige Fenster der
        # ursprünglichen Regel – die Ende-Regel bestimmt nur, wo er aufhört.
        er = _end_of_play(v, s, p, mode="fest")
        path_chk = float(np.hypot(np.diff(X[s:er + 1]), np.diff(Y[s:er + 1])).sum())
        path = float(np.hypot(np.diff(X[s:e + 1]), np.diff(Y[s:e + 1])).sum())
        if path_chk < PATH_MIN:
            continue
        peak = float(v[s:e + 1].max())
        scored.append(dict(s=s, e=e, peak=peak, still=int(st), path=path,
                           typ=typ,
                           score=peak + 0.15 * min(st, 10)))

    # Non-Maximum-Suppression: stärkster Kandidat zuerst
    scored.sort(key=lambda q: -q["score"])
    plays = []
    for q in scored:
        if all(abs(q["s"] - o["s"]) >= MIN_GAP_S and
               (q["s"] > o["e"] or q["e"] < o["s"]) for o in plays):
            plays.append(q)
    plays.sort(key=lambda q: q["s"])
    return plays


def stability_scores(df, plays, n=None, rng_range=None, seed=0):
    """Anteil von n Durchläufen mit zufällig um ±rng_range veränderten
    Parametern, in denen jeder Spielzug (Snap ±STAB_MATCH_S s) wieder
    gefunden wird. 1,0 = hängt nicht an der genauen Parameterwahl."""
    n = n or STAB_N
    rng_range = STAB_RANGE if rng_range is None else rng_range
    mod = sys.modules[__name__]
    base = {k: getattr(mod, k) for k in STAB_PARAMS}
    rng = np.random.default_rng(seed)
    snaps = np.array([q["s"] for q in plays])
    hits = np.zeros(len(plays))
    if not len(plays):
        return hits
    try:
        for _ in range(n):
            for k, v in base.items():
                nv = v * (1 + rng.uniform(-rng_range, rng_range))
                setattr(mod, k, max(1, int(round(nv))) if k in STAB_INT else nv)
            found = np.array([q["s"] for q in detect_plays(df)])
            if len(found):
                hits += np.min(np.abs(snaps[:, None] - found[None, :]), axis=1) <= STAB_MATCH_S
    finally:
        for k, v in base.items():
            setattr(mod, k, v)
    return hits / n


def detect_pauses(df, plays):
    """Lücken ohne Spielzug ≥ PAUSE_MIN_S (inkl. Anfang/Ende) = Pause/Seitenlinie."""
    T = df.t.to_numpy()
    marks = [0.0] + [x for q in plays for x in (T[q["s"]], T[q["e"]])] + [T[-1]]
    pauses = []
    for a, b in zip(marks[0::2], marks[1::2]):
        if b - a >= PAUSE_MIN_S:
            pauses.append((round(a, 1), round(b, 1)))
    return pauses


# ============================================================
# ROUTEN: NORMIEREN & KLASSIFIZIEREN
# ============================================================
def normalize_play(df, q, pre=2):
    """Route relativ zum Snap, gedreht: erste Bewegung (Drop) zeigt nach −y."""
    s, e = q["s"], q["e"]
    X = df.x.to_numpy()[s:e + 1] - df.x.iat[s]
    Y = df.y.to_numpy()[s:e + 1] - df.y.iat[s]
    d = np.hypot(X, Y)
    k = int(np.argmax(d >= DROP_REF_M)) if (d >= DROP_REF_M).any() else len(d) - 1
    hx, hy = X[k], Y[k]
    ang = np.arctan2(hy, hx) - (-np.pi / 2)      # Heading → (0, −1)
    c, si = np.cos(-ang), np.sin(-ang)
    nx, ny = X * c - Y * si, X * si + Y * c
    return nx, ny


# ============================================================
# ROUTEN-MODELL (Entscheidungsbaum, an NFL-Daten gelernt: src/route_model.py)
# ============================================================
ROUTE_RULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_rules.json")
# Experimentell und standardmäßig aus: Der Baum trifft an NFL-Testspielen nur
# ~45 % (balanced) und überträgt sich schlecht auf Amateur-Tempo (siehe
# docs/validierung.md, Abschnitt 5). Mit True landen „modell“/„modell_anteil“
# zusätzlich in CSV und plays.html.
USE_ROUTE_MODEL = False


def route_features(df, s, window=6, attack=None):
    """Merkmale aus dem festen Fenster [Snap, Snap + window] im normierten
    Rahmen: y > 0 = Richtung der ersten Bewegung, seitlich gespiegelt, sodass
    das Ende rechts liegt. attack = ±1: echte Angriffsrichtung in x statt der
    ersten Bewegung (nur NFL-Vergleich)."""
    e = min(len(df) - 1, s + window)
    if attack is None:
        nx, ny = normalize_play(df, {"s": s, "e": e})
        nx, ny = -nx, -ny
    else:
        X = df.x.to_numpy()[s:e + 1] - df.x.iat[s]; Y = df.y.to_numpy()[s:e + 1] - df.y.iat[s]
        ny, nx = attack * X, -attack * Y
    if nx[-1] < 0:
        nx = -nx
    v = df.speed_raw.to_numpy()[s:e + 1]
    seg = np.hypot(np.diff(nx), np.diff(ny))
    path = float(seg.sum()) or 1e-6
    net = float(np.hypot(nx[-1], ny[-1]))
    k2 = min(2, len(nx) - 1); k3 = min(3, len(nx) - 1)
    return {
        "tiefe_max": float(ny.max()), "tiefe_ende": float(ny[-1]),
        "seite_ende": float(nx[-1]), "seite_max": float(np.abs(nx).max()),
        "weg": path, "gerade": net / path,
        "winkel_ende": float(np.degrees(np.arctan2(nx[-1], ny[-1]))),
        "winkel_2_6": float(np.degrees(np.arctan2(nx[-1] - nx[k2], ny[-1] - ny[k2]))),
        "tiefe_3s": float(ny[k3]), "seite_3s": float(nx[k3]),
        "v_max": float(v.max()), "t_vmax": float(np.argmax(v)), "v_ende": float(v[-1]),
        # tempo-unabhängige Form (relativ zum Laufweg) – übertragbar von NFL auf Amateure
        "tiefe_ende_rel": float(ny[-1]) / path, "seite_ende_rel": float(nx[-1]) / path,
        "tiefe_max_rel": float(ny.max()) / path, "seite_max_rel": float(np.abs(nx).max()) / path,
        "tiefe_3s_rel": float(ny[k3]) / path, "seite_3s_rel": float(nx[k3]) / path,
    }


def _load_route_rules():
    try:
        with open(ROUTE_RULES, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def route_model(df, s, side):
    """Klasse + Anteil der Trainingsfälle im Blatt, oder (None, None)."""
    rules = _load_route_rules()
    if not rules or side not in rules:
        return None, None
    f = route_features(df, s, rules.get("fenster_s", 6))
    n = rules[side]
    while "klasse" not in n:
        n = n["links"] if f[n["merkmal"]] <= n["schwelle"] else n["rechts"]
    return n["klasse"], n["anteil"]


def classify(nx, ny, q):
    net = float(np.hypot(nx[-1], ny[-1]))
    seg = np.hypot(np.diff(nx), np.diff(ny))
    straight = net / max(seg.sum(), 1e-6)
    info = {"net_m": round(net, 1), "straightness": round(straight, 2),
            "drop_m": round(float(max(0.0, -ny.min())), 1), "break_idx": None}
    if q["path"] >= 25 and straight >= 0.85 and q["peak"] >= 5.0:
        return "Langer Sprint (evtl. Drill)", info
    if net < 3.0:
        return "Kurz / Position gehalten", info

    # Break: erste Stelle, an der die Laufrichtung > BREAK_DEG von „nach hinten“ abweicht
    hd = np.degrees(np.arctan2(np.diff(nx), -np.diff(ny)))   # 0° = nach hinten
    b = None
    for j in range(len(hd)):
        if seg[j] > 0.4 and abs(hd[j]) > BREAK_DEG and -ny[j] >= 1.0:
            b = j
            break
    if b is None:
        return "Drop tief (gerade)", info
    info["break_idx"] = int(b)
    vx, vy = nx[-1] - nx[b], ny[-1] - ny[b]
    if np.hypot(vx, vy) < 2.0:
        return "Drop tief (gerade)", info
    phi = np.degrees(np.arctan2(vx, vy))     # 0° = nach vorne, ±180° = nach hinten
    side = "rechts" if vx > 0 else "links"
    if abs(phi) <= 45:
        return "Drop + nach vorne", info
    if abs(phi) < 135:
        return f"Drop + Break {side}", info
    return f"Drop tief, versetzt {side}", info


def classify_offense(nx, ny, q):
    """Offense: Route ist so gedreht, dass der Stem (erste ~2 m) nach +y zeigt."""
    net = float(np.hypot(nx[-1], ny[-1]))
    seg = np.hypot(np.diff(nx), np.diff(ny))
    straight = net / max(seg.sum(), 1e-6)
    info = {"net_m": round(net, 1), "straightness": round(straight, 2),
            "drop_m": round(float(max(0.0, ny.max())), 1), "break_idx": None}
    if net < 3.0:
        return "Kurz / Position gehalten", info
    hd = np.degrees(np.arctan2(np.diff(nx), np.diff(ny)))     # 0° = upfield
    b = None
    for j in range(len(hd)):
        if seg[j] > 0.4 and abs(hd[j]) > BREAK_DEG and ny[j] >= 1.0:
            b = j
            break
    if b is None:
        return "Go / gerade tief", info
    info["break_idx"] = int(b)
    vx, vy = nx[-1] - nx[b], ny[-1] - ny[b]
    if np.hypot(vx, vy) < 2.0:
        return "Go / gerade tief", info
    phi = np.degrees(np.arctan2(vx, vy))     # 0° = upfield, ±180° = zurück
    side = "rechts" if vx > 0 else "links"
    if abs(phi) <= 45:
        return f"Stem + diagonal tief {side}", info
    if abs(phi) < 135:
        return f"Stem + Break {side}", info
    return "Stem + zurück (Hitch/Comeback)", info


def _i(x):
    return None if x is None or not np.isfinite(x) else int(round(float(x)))


# ============================================================
# SESSION → DATEN
# ============================================================
def analyse_session(path):
    name = os.path.splitext(os.path.basename(path))[0]
    df = load_session(path)
    plays = detect_plays(df)
    pauses = detect_pauses(df, plays)
    T = df.t.to_numpy()
    v = df.speed_raw.to_numpy()
    ts0 = pd.Timestamp(df.timestamp.iloc[0]).tz_localize("UTC").tz_convert("Europe/Berlin")

    role = ROLES.get(name, "Rolle nicht angegeben")
    stab = stability_scores(df, plays)
    hr = df.heart_rate.interpolate(limit_direction="both").to_numpy()
    tsx = df.timestamp
    rows, out = [], []
    for i, q in enumerate(plays, 1):
        nx, ny = normalize_play(df, q)
        if role == "Offense":          # um 180° drehen: Stem zeigt nach vorne
            nx, ny = -nx, -ny
            rtype, info = classify_offense(nx, ny, q)
        else:
            rtype, info = classify(nx, ny, q)
        s, e = q["s"], q["e"]
        mk, ma = (route_model(df, s, "Offense" if role == "Offense" else "Defense")
                  if USE_ROUTE_MODEL else (None, None))
        lo, hi = max(0, s - 5), min(len(df) - 1, e + 5)
        clock = (ts0 + pd.Timedelta(seconds=float(T[s]))).strftime("%H:%M:%S")
        row = {
            "nr": i, "uhrzeit": clock, "t_min": round(T[s] / 60, 2),
            "dauer_s": int(e - s), "peak_kmh": round(q["peak"] * 3.6, 1),
            "weg_m": round(q["path"], 1), "netto_m": info["net_m"],
            "drop_m": info["drop_m"], "stillstand_s": q["still"],
            "trigger": q["typ"], "stabilitaet": round(float(stab[i - 1]), 2), "route": rtype,
            **({"modell": mk, "modell_anteil": ma} if USE_ROUTE_MODEL else {}),
            # Belastung
            "acc_max": round(float(np.max(np.diff(v[s:e + 1]), initial=0.0)), 1),
            "hf_snap": _i(hr[s]),
            "hf_max": _i(np.nanmax(hr[s:min(len(hr), e + 16)])),
            "hf_30s_nach": _i(hr[e + 30]) if e + 30 < len(hr) else None,
        }
        row["hf_anstieg"] = (row["hf_max"] - row["hf_snap"]) if None not in (row["hf_max"], row["hf_snap"]) else None
        row["hf_erholung_30s"] = (row["hf_max"] - row["hf_30s_nach"]) if None not in (row["hf_max"], row["hf_30s_nach"]) else None
        rows.append(row)
        out.append({
            **row,
            "nx": [round(float(a), 1) for a in nx],
            "ny": [round(float(a), 1) for a in ny],
            "v": [round(float(a), 2) for a in v[s:e + 1]],
            "brk": info["break_idx"],
            # echte Feldposition (u = Längsachse, w = Querachse)
            "fu": [round(float(a), 1) for a in df.u.to_numpy()[s:e + 1]],
            "fw": [round(float(a), 1) for a in df.w.to_numpy()[s:e + 1]],
            # absolute Zeit (UTC-Epoche) für den Replay
            "ts_snap": float(pd.Timestamp(tsx.iat[s]).timestamp()),
            "ts_end": float(pd.Timestamp(tsx.iat[e]).timestamp()),
            # Speed-/HF-Kontext ±5 s
            "ctx_hr": [_i(hr[j]) for j in range(lo, hi + 1)],
            "ctx_t": [round(float(T[j] - T[s]), 0) for j in range(lo, hi + 1)],
            "ctx_v": [round(float(v[j]), 2) for j in range(lo, hi + 1)],
        })

    # Pause bis zum nächsten Snap (Arbeit:Pause)
    for a, b, r in zip(out, out[1:] + [None], rows):
        a["pause_bis_naechster_s"] = r["pause_bis_naechster_s"] = (
            int(round(b["ts_snap"] - a["ts_end"])) if b else None)

    step = 5  # Timeline/Feld: jede 5. Sekunde reicht
    return {
        "name": name,
        "date": pd.to_datetime(name[:8], format="%y-%m-%d").strftime("%d.%m.%Y") if name[:8].count("-") == 2 else ts0.strftime("%d.%m.%Y"),
        "rec_date": ts0.strftime("%d.%m.%Y"),
        "start": ts0.strftime("%H:%M"),
        "role": role,
        "game_min": GAME_MIN,
        "plays": out,
        "pauses": pauses,
        "tl_t": [round(float(a), 0) for a in T],
        "tl_v": [round(float(a), 2) for a in v],
        "tl_hr": [_i(a) for a in hr],
        "field_u": [round(float(a), 1) for a in df.u.to_numpy()[::step]],
        "field_w": [round(float(a), 1) for a in df.w.to_numpy()[::step]],
    }, pd.DataFrame(rows).convert_dtypes()


def main(target):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(target, "*.fit"))) if os.path.isdir(target) else [target]
    out_dir = os.path.join(root, "output")
    os.makedirs(os.path.join(out_dir, "plays"), exist_ok=True)

    sessions = []
    for f in files:
        data, table = analyse_session(f)
        sessions.append(data)
        table.to_csv(os.path.join(out_dir, "plays", f"plays_{data['name']}.csv"),
                     index=False, sep=";", decimal=",", encoding="utf-8-sig")
        n_hi = int((table.stabilitaet >= STAB_ROBUST).sum()) if len(table) else 0
        print(f"  {data['name']}  {data['role']:22s} {len(table):3d} Spielzüge "
              f"({n_hi} stabil ≥ {STAB_ROBUST:.0%}), {len(data['pauses'])} Pausen")
        if len(table):
            print("     " + ", ".join(f"{k}: {v}" for k, v in table.route.value_counts().items()))

    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plays_template.html"),
               encoding="utf-8").read()
    params = {k: globals()[k] for k in ("GAME_MIN", "STILL_V", "MIN_STILL_S", "PEAK_MIN",
                                        "BURST_PEAK", "BURST_RISE", "PATH_MIN",
                                        "MAX_DUR_S", "MIN_GAP_S", "PAUSE_MIN_S",
                                        "STAB_N", "STAB_RANGE", "STAB_ROBUST")}
    html = (tpl.replace("/*__DATA__*/null", json.dumps(sessions, ensure_ascii=False, separators=(",", ":")))
               .replace("/*__TYPES__*/null", json.dumps(ROUTE_TYPES, ensure_ascii=False))
               .replace("/*__PARAMS__*/null", json.dumps(params))
               .replace("/*__COLORS__*/null", json.dumps(ROUTE_COLORS, ensure_ascii=False)))
    path = os.path.join(out_dir, "plays.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"\n  → {path}")
    return path


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "data", "trainingMonarchs"))
