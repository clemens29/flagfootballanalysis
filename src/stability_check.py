"""
stability_check.py
------------------
Validierung der Spielzug-Erkennung ohne Video – an den eigenen Trainingsdaten.

1. Stabilität (Sensitivitätsanalyse)
   a) Jeder Parameter einzeln um −30/−15/+15/+30 % (ganzzahlige um ±1/±2)
      verändert: Wie stark ändert sich die Zahl der Spielzüge, und wie viele
      der ursprünglich erkannten Spielzüge (Snap ±3 s) bleiben erhalten?
   b) Monte Carlo: N_MC Durchläufe, alle Parameter gleichzeitig zufällig
      ±20 %. Pro Spielzug: in wie vielen Durchläufen wird er wiedergefunden?
      (= Stabilitätswert, ≥ 0,9 = „robuster Spielzug“)

2. Plausibilität
   Snap-zu-Snap-Abstand innerhalb eines Drives, Spielzugdauer und Spielzüge
   pro Drive – verglichen mit den Regeln (IFAF Flag: 25-s-Play-Clock,
   7 s Wurfzeit, 4 Downs bis zur Mitte + 4 bis zur Endzone) und, falls der
   Big-Data-Bowl-Ordner angegeben ist, mit echten NFL-Snap-Abständen.

Verwendung
    python src/stability_check.py
    python src/stability_check.py --nfl "C:/Users/Anwender/Downloads/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"

Ausgabe in output/validierung/
"""
import os
import sys
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import play_detector as P  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "output", "validierung")
PARAMS = ["STILL_V", "MIN_STILL_S", "RISE_WIN_S", "PEAK_MIN", "BURST_PEAK",
          "BURST_RISE", "BURST_BACK", "PATH_MIN", "MAX_DUR_S", "MIN_GAP_S"]
INT_PARAMS = {"MIN_STILL_S", "RISE_WIN_S", "BURST_BACK", "MAX_DUR_S", "MIN_GAP_S"}
MATCH_S = 3          # gleicher Spielzug, wenn Snaps ≤ 3 s auseinander
N_MC = 200
MC_RANGE = 0.20

# Regeln / Referenzen
IFAF_PLAY_CLOCK_S = 25      # IFAF Flag Rules R 7-1-1b
IFAF_PASS_LIMIT_S = 7       # IFAF Flag Rules R 7-1-3g
IFAF_MAX_DOWNS = 8          # 4 Downs bis zur Mitte + 4 bis zur Endzone (R 5-1-1)


# ============================================================
def run(sessions, overrides=None):
    base = {k: getattr(P, k) for k in PARAMS}
    try:
        for k, v in (overrides or {}).items():
            setattr(P, k, v)
        return {n: [d.t.iat[q["s"]] for q in P.detect_plays(d)] for n, d in sessions.items()}
    finally:
        for k, v in base.items():
            setattr(P, k, v)


def match(a, b, tol=MATCH_S):
    """Anteil von a, die in b (±tol) wiedergefunden werden."""
    if not len(a):
        return np.nan
    b = np.asarray(b)
    return float(np.mean([len(b) and np.min(np.abs(b - x)) <= tol for x in a]))


def compare(base, new):
    nb = sum(len(v) for v in base.values()); nn = sum(len(v) for v in new.values())
    kept = sum(match(base[k], new[k]) * len(base[k]) for k in base if len(base[k])) / max(nb, 1)
    prec = sum(match(new[k], base[k]) * len(new[k]) for k in new if len(new[k])) / max(nn, 1)
    f1 = 2 * kept * prec / (kept + prec) if kept + prec else 0
    return nb, nn, kept, prec, f1


def perturb(name, f):
    v = getattr(P, name)
    if name in INT_PARAMS:
        step = {-0.3: -2, -0.15: -1, 0.15: 1, 0.3: 2}[f]
        return max(1, int(v) + step)
    return round(v * (1 + f), 3)


# ============================================================
def stability(sessions):
    base = run(sessions)
    rows = []
    for name in PARAMS:
        for f in (-0.3, -0.15, 0.15, 0.3):
            val = perturb(name, f)
            new = run(sessions, {name: val})
            nb, nn, kept, prec, f1 = compare(base, new)
            rows.append({"parameter": name, "basis": getattr(P, name), "neu": val,
                         "änderung": f"{'+' if f > 0 else ''}{int(f*100)} %",
                         "spielzüge_basis": nb, "spielzüge_neu": nn,
                         "anzahl_änderung_%": round(100 * (nn - nb) / nb, 1),
                         "basis_wiedergefunden_%": round(100 * kept, 1),
                         "neue_auch_in_basis_%": round(100 * prec, 1), "F1": round(f1, 3)})
    single = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    mc_rows, found = [], {n: np.zeros(len(v)) for n, v in base.items()}
    for i in range(N_MC):
        ov = {}
        for name in PARAMS:
            v = getattr(P, name)
            nv = v * (1 + rng.uniform(-MC_RANGE, MC_RANGE))
            ov[name] = max(1, int(round(nv))) if name in INT_PARAMS else round(nv, 3)
        new = run(sessions, ov)
        nb, nn, kept, prec, f1 = compare(base, new)
        mc_rows.append({"lauf": i, **ov, "spielzüge": nn, "basis_wiedergefunden_%": 100 * kept,
                        "neue_auch_in_basis_%": 100 * prec, "F1": f1})
        for n in base:
            b = np.asarray(new[n])
            for j, x in enumerate(base[n]):
                if len(b) and np.min(np.abs(b - x)) <= MATCH_S:
                    found[n][j] += 1
    mc = pd.DataFrame(mc_rows)
    per_play = pd.concat([pd.DataFrame({"session": n, "nr": np.arange(1, len(v) + 1),
                                        "t_min": np.round(np.asarray(base[n]) / 60, 2),
                                        "stabilität": found[n] / N_MC})
                          for n, v in base.items()], ignore_index=True)
    return base, single, mc, per_play


# ============================================================
def plausibility(sessions_data):
    rows, drives = [], []
    for name, data in sessions_data.items():
        plays = data["plays"]
        snaps = np.array([p["t_min"] * 60 for p in plays])
        durs = np.array([p["dauer_s"] for p in plays])
        gaps = np.diff(snaps)
        # Drive = Folge von Spielzügen ohne Pause ≥ PAUSE_MIN_S
        cut = np.r_[0, np.where(gaps >= P.PAUSE_MIN_S)[0] + 1, len(snaps)]
        sizes = np.diff(cut)
        for g in gaps[gaps < P.PAUSE_MIN_S]:
            rows.append({"session": name, "rolle": data["role"], "snap_abstand_s": g})
        for k, sz in enumerate(sizes):
            drives.append({"session": name, "rolle": data["role"], "drive": k + 1, "spielzüge": int(sz)})
        for d in durs:
            rows.append({"session": name, "rolle": data["role"], "dauer_s": d})
    return pd.DataFrame(rows), pd.DataFrame(drives)


def nfl_snap_gaps(bdb_dir):
    """Snap-zu-Snap-Abstand in echten NFL-Drives (gleiches Spiel, gleiche Ballbesitz-Mannschaft)."""
    pp = pd.read_csv(os.path.join(bdb_dir, "player_play.csv"),
                     usecols=["game_id", "play_id", "possession_team"]).drop_duplicates(["game_id", "play_id"])
    snaps = []
    for f in sorted(glob.glob(os.path.join(bdb_dir, "game_tracking_*.csv")))[:1]:
        for c in pd.read_csv(f, usecols=["game_id", "play_id", "time", "event"], chunksize=3_000_000):
            snaps.append(c[c.event == "ball_snap"].drop_duplicates(["game_id", "play_id"]))
    s = pd.concat(snaps).drop_duplicates(["game_id", "play_id"])
    s["time"] = pd.to_datetime(s.time)
    s = s.merge(pp, on=["game_id", "play_id"]).sort_values(["game_id", "time"])
    s["gap"] = s.groupby("game_id").time.diff().dt.total_seconds()
    same = s.possession_team.eq(s.groupby("game_id").possession_team.shift())
    return s.loc[same & (s.gap < 120), "gap"].to_numpy()


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "trainingMonarchs"))
    ap.add_argument("--nfl", default=None, help="Big-Data-Bowl-Ordner (optional, für NFL-Snap-Abstände)")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    os.makedirs(OUT_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.data, "*.fit")))
    sessions = {os.path.splitext(os.path.basename(f))[0]: P.load_session(f) for f in files}
    print("Stabilität …")
    base, single, mc, per_play = stability(sessions)
    single.to_csv(os.path.join(OUT_DIR, "stabilitaet_einzeln.csv"), index=False, sep=";", decimal=",")
    mc.to_csv(os.path.join(OUT_DIR, "stabilitaet_montecarlo.csv"), index=False, sep=";", decimal=",")
    per_play.to_csv(os.path.join(OUT_DIR, "stabilitaet_je_spielzug.csv"), index=False, sep=";", decimal=",")

    print("Plausibilität …")
    sdata = {os.path.splitext(os.path.basename(f))[0]: P.analyse_session(f)[0] for f in files}
    plaus, drives = plausibility(sdata)
    plaus.to_csv(os.path.join(OUT_DIR, "plausibilitaet.csv"), index=False, sep=";", decimal=",")
    drives.to_csv(os.path.join(OUT_DIR, "drives.csv"), index=False, sep=";", decimal=",")
    nfl = nfl_snap_gaps(a.nfl) if a.nfl else None
    if nfl is not None:
        pd.Series(nfl, name="snap_abstand_s").to_csv(os.path.join(OUT_DIR, "nfl_snap_abstaende.csv"), index=False)

    # ---------- Plots ----------
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    pv = single.pivot(index="parameter", columns="änderung", values="anzahl_änderung_%")[
        ["-30 %", "-15 %", "+15 %", "+30 %"]]
    pv.plot.barh(ax=ax[0], color=["#2c7fb8", "#7fcdbb", "#fdae61", "#d7191c"])
    ax[0].axvline(0, c="k", lw=.8); ax[0].set(xlabel="Änderung der Spielzug-Anzahl (%)", ylabel="",
                                             title="Ein Parameter verändert, Rest fest")
    ax[0].grid(axis="x", alpha=.3)
    ax[1].hist(per_play["stabilität"], bins=np.linspace(0, 1, 11), color="#2c7fb8", edgecolor="white")
    ax[1].set(xlabel="Anteil der 200 Zufalls-Durchläufe, in denen der Spielzug wieder gefunden wird",
              ylabel="Spielzüge", title=f"Monte Carlo: alle Parameter zugleich ±{int(MC_RANGE*100)} %")
    ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "stabilitaet.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    g = plaus.snap_abstand_s.dropna()
    bins = np.arange(0, P.PAUSE_MIN_S + 10, 10)
    ax[0].hist(g, bins=bins, color="#2c7fb8", edgecolor="white", density=True, label="eigene Daten")
    if nfl is not None:
        ax[0].hist(nfl, bins=bins, histtype="step", color="k", lw=1.5, density=True, label="NFL (BDB)")
    ax[0].axvline(IFAF_PLAY_CLOCK_S, c="r", ls="--", label=f"IFAF Play-Clock {IFAF_PLAY_CLOCK_S} s")
    ax[0].set(xlabel="Snap-zu-Snap im Drive (s)", ylabel="Dichte", title="Abstand zwischen Snaps")
    ax[0].legend(fontsize=8)
    d = plaus.dauer_s.dropna()
    ax[1].hist(d, bins=np.arange(0, P.MAX_DUR_S + 2, 1), color="#2c7fb8", edgecolor="white")
    ax[1].axvline(IFAF_PASS_LIMIT_S, c="r", ls="--", label=f"IFAF Wurfzeit {IFAF_PASS_LIMIT_S} s")
    ax[1].axvline(P.MAX_DUR_S, c="gray", ls=":", label=f"Obergrenze Detektor {P.MAX_DUR_S} s")
    ax[1].set(xlabel="Spielzugdauer (s)", ylabel="Spielzüge", title="Dauer Snap → Ende"); ax[1].legend(fontsize=8)
    ax[2].hist(drives.spielzüge, bins=np.arange(0.5, drives.spielzüge.max() + 1.5, 1), color="#2c7fb8", edgecolor="white")
    ax[2].axvline(IFAF_MAX_DOWNS + .5, c="r", ls="--", label=f"IFAF max. {IFAF_MAX_DOWNS} Downs (ohne Extrapunkt)")
    ax[2].set(xlabel="Spielzüge pro Drive", ylabel="Drives", title="Drive-Länge (zwischen Pausen)")
    ax[2].legend(fontsize=8)
    for x in ax: x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "plausibilitaet.png"), dpi=140); plt.close(fig)

    # ---------- Kurzfassung ----------
    q = lambda s, p: float(np.percentile(s, p))
    lines = [
        f"Spielzüge (Basis): {sum(len(v) for v in base.values())}",
        f"Einzelparameter ±15 %: Anzahl ändert sich um max. "
        f"{single[single['änderung'].isin(['-15 %','+15 %'])]['anzahl_änderung_%'].abs().max():.0f} %, "
        f"Median-F1 {single[single['änderung'].isin(['-15 %','+15 %'])]['F1'].median():.2f}",
        f"Einzelparameter ±30 %: max. {single['anzahl_änderung_%'].abs().max():.0f} %, Median-F1 {single['F1'].median():.2f}",
        f"Empfindlichster Parameter: {single.loc[single['F1'].idxmin(), 'parameter']} "
        f"({single.loc[single['F1'].idxmin(), 'änderung']}, F1 {single['F1'].min():.2f})",
        f"Monte Carlo ±{int(MC_RANGE*100)} %: Spielzüge {mc['spielzüge'].median():.0f} "
        f"[{q(mc['spielzüge'],5):.0f}–{q(mc['spielzüge'],95):.0f}], F1 Median {mc.F1.median():.2f}",
        f"Robuste Spielzüge (≥ 90 % der Läufe): {100*(per_play['stabilität']>=0.9).mean():.0f} %, "
        f"wackelige (< 50 %): {100*(per_play['stabilität']<0.5).mean():.0f} %",
        f"Snap-Abstand im Drive: Median {g.median():.0f} s (IQR {q(g,25):.0f}–{q(g,75):.0f} s)"
        + (f"; NFL: Median {np.median(nfl):.0f} s (IQR {q(nfl,25):.0f}–{q(nfl,75):.0f})" if nfl is not None else ""),
        f"Spielzugdauer: Median {d.median():.0f} s (IQR {q(d,25):.0f}–{q(d,75):.0f} s); "
        f"am Limit {P.MAX_DUR_S} s: {100*(d>=P.MAX_DUR_S).mean():.0f} %",
        f"Spielzüge pro Drive: Median {drives.spielzüge.median():.0f}, max {drives.spielzüge.max()}, "
        f"Drives > {IFAF_MAX_DOWNS}: {(drives.spielzüge>IFAF_MAX_DOWNS).sum()} von {len(drives)}",
    ]
    with open(os.path.join(OUT_DIR, "kurzfassung.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nGespeichert in {os.path.normpath(OUT_DIR)}")


if __name__ == "__main__":
    main()
