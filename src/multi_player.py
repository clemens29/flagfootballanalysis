"""
multi_player.py
---------------
Mehrere Spieler (je eine .fit) gemeinsam analysieren: Spielzüge, Kennzahlen,
gemeinsame Spielzüge, Speed/HF auf einer Zeitachse.

  --align absolut   gleiche Einheit: Uhrzeit ist die gemeinsame Zeitachse
  --align relativ   verschiedene Tage: jeder Spieler ab Beginn seiner Gametime
  --tol S           Snaps, die höchstens S Sekunden auseinanderliegen, gelten
                    als „gemeinsamer Spielzug" (Standard 5)
  --name=pfad       Spielername setzen (sonst Dateiname)

Beispiele:
  python src/multi_player.py data/trainingMonarchs/26-10-15.fit data/trainingMonarchs/26-10-29.fit --align relativ
  python src/multi_player.py Clemens=a.fit Jonas=b.fit --align absolut
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from play_detector import load_session, detect_plays, ROLES  # noqa: E402


# ------------------------------------------------------------
# Spieler laden
# ------------------------------------------------------------
def load_player(spec):
    name, _, path = spec.partition("=") if "=" in spec else ("", "", spec)
    base = os.path.splitext(os.path.basename(path))[0]
    df = load_session(path)                 # letzte GAME_MIN Minuten, x/y/u/w/t
    return {"name": name or base, "file": base,
            "role": ROLES.get(base, "?"),
            "df": df, "plays": detect_plays(df)}


def add_axis(players, align):
    """Spalte p['x'] = gemeinsame Zeitachse in Sekunden."""
    if align == "absolut":
        ep = {i: p["df"].timestamp.astype("int64").to_numpy() / 1e9
              for i, p in enumerate(players)}
        t0 = min(e[0] for e in ep.values())
        for i, p in enumerate(players):
            p["x"] = ep[i] - t0
        # Überschneidung prüfen
        lo = max(p["x"][0] for p in players)
        hi = min(p["x"][-1] for p in players)
        if hi <= lo:
            print("  Hinweis: Die Aufzeichnungen überschneiden sich zeitlich nicht"
                  " – --align relativ verwenden.")
    else:
        for p in players:
            p["x"] = p["df"].t.to_numpy()


# ------------------------------------------------------------
# Kennzahlen je Spieler
# ------------------------------------------------------------
def player_table(players):
    rows = []
    for p in players:
        df, pl = p["df"], p["plays"]
        hr = df.heart_rate
        dur = [q["e"] - q["s"] for q in pl]
        peak = [q["peak"] * 3.6 for q in pl]
        rows.append({
            "Spieler": p["name"], "Rolle": p["role"],
            "Spielzüge": len(pl),
            "Dauer_med_s": round(float(np.median(dur)), 1) if dur else None,
            "Top_kmh": round(max(peak), 1) if peak else None,
            "Peak_med_kmh": round(float(np.median(peak)), 1) if peak else None,
            "Weg_ges_m": round(sum(q["path"] for q in pl)),
            "HF_mean": round(hr.mean(), 1) if hr.notna().any() else None,
            "HF_max": int(hr.max()) if hr.notna().any() else None,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Gemeinsame Spielzüge
# ------------------------------------------------------------
def shared_plays(players, tol):
    """Snaps aller Spieler sortieren und zu Gruppen zusammenfassen
    (neue Gruppe, wenn der Abstand zum ersten Snap der Gruppe > tol)."""
    snaps = sorted((p["x"][q["s"]], i)
                   for i, p in enumerate(players) for q in p["plays"])
    groups, cur = [], []
    for t, i in snaps:
        if cur and t - cur[0][0] > tol:
            groups.append(cur)
            cur = []
        cur.append((t, i))
    if cur:
        groups.append(cur)

    rows = []
    for g in groups:
        who = sorted({players[i]["name"] for _, i in g})
        if len(who) < 2:
            continue
        ts = [t for t, _ in g]
        rows.append({"t_min": round(min(ts) / 60, 2), "Spieler": ", ".join(who),
                     "Anzahl": len(who), "Streuung_s": round(max(ts) - min(ts), 1)})
    return pd.DataFrame(rows), len(groups)


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------
def plot_players(players, align):
    n = len(players)
    fig, axes = plt.subplots(n + 1, 1, figsize=(14, 2.4 * n + 3), sharex=True)
    colors = plt.cm.tab10.colors
    for k, (p, ax) in enumerate(zip(players, axes[:-1])):
        x = p["x"] / 60
        ax.plot(x, p["df"].speed_raw * 3.6, color=colors[k % 10], lw=0.9)
        for q in p["plays"]:
            ax.axvspan(x[q["s"]], x[q["e"]], color="#ff9800", alpha=0.35)
        ax.set_ylabel(f"{p['name']}\nkm/h")
        ax.grid(alpha=.3)
    ax = axes[-1]
    for k, p in enumerate(players):
        ax.plot(p["x"] / 60,
                p["df"].heart_rate.rolling(10, center=True, min_periods=1).mean(),
                color=colors[k % 10], lw=1.2, label=p["name"])
    ax.set_ylabel("HF (bpm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    ax.set_xlabel("Minuten ab Gametime-Beginn" if align == "relativ"
                  else "Minuten ab frühestem Beginn")
    fig.suptitle("Spieler im Vergleich (orange = erkannte Spielzüge)")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
def run(specs, align="relativ", tol=5.0, show=True):
    players = [load_player(s) for s in specs]
    add_axis(players, align)

    print("\n--- Kennzahlen je Spieler ---")
    print(player_table(players).to_string(index=False))

    sh, n_groups = shared_plays(players, tol)
    print(f"\n--- Gemeinsame Spielzüge (Snaps ≤ {tol:g} s auseinander) ---")
    if sh.empty:
        print("  keine")
    else:
        print(sh.to_string(index=False))
    print(f"  {len(sh)} von {n_groups} Snap-Gruppen enthalten mehrere Spieler")
    if align == "relativ":
        print("  Hinweis: --align relativ = verschiedene Tage, Überschneidungen sind Zufall.")

    if show:
        plot_players(players, align)
    return players


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("players", nargs="+", help="[Name=]pfad.fit")
    ap.add_argument("--align", choices=["absolut", "relativ"], default="relativ")
    ap.add_argument("--tol", type=float, default=5.0)
    a = ap.parse_args()
    run(a.players, a.align, a.tol)