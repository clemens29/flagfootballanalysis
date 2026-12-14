"""
hr_compare.py
-------------
Herzfrequenz-Vergleich mehrerer Aufzeichnungen (FIT oder TCX).

  --align absolut   gleiche Einheit: alle auf das Zeitfenster der ERSTEN Datei
  --align relativ   verschiedene Tage: jede Datei bekommt ihr eigenes Fenster,
                    x-Achse = Minuten ab Fensterbeginn
  --anchor ende|start   (nur relativ) letzte bzw. erste N Minuten jeder Datei
  --min N               Fensterlänge in Minuten (Standard 60)
  --hfmax datei=wert    echter HF_max je Datei (mehrfach möglich)

Beispiele:
  python src/hr_compare.py a.fit b.tcx
  python src/hr_compare.py 26-10-15.fit 26-11-05.fit 26-12-02.tcx --align relativ
  python src/hr_compare.py a.fit b.tcx --align relativ --anchor start --min 45 --hfmax b.tcx=192
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_any

GAME_MIN = 60
# Zonen in % von HF_max
HR_ZONES = {"Z1 <60%": (0, .6), "Z2 60-70%": (.6, .7), "Z3 70-80%": (.7, .8),
            "Z4 80-90%": (.8, .9), "Z5 >=90%": (.9, 9)}


def _berlin(ts):
    return ts.dt.tz_localize("UTC").dt.tz_convert("Europe/Berlin")


def _window_bounds(df, game_min, align, anchor, ref_bounds):
    """Zeitfenster [t0, t1] für eine Datei bestimmen."""
    if align == "absolut":
        return ref_bounds
    if anchor == "start":
        t0 = df.timestamp.min()
        return t0, t0 + pd.Timedelta(minutes=game_min)
    t1 = df.timestamp.max()
    return t1 - pd.Timedelta(minutes=game_min), t1


def hr_summary(df, label, date, hr_max):
    hr = df["heart_rate"].dropna()
    out = {"Aufzeichnung": label, "Datum": date,
           "Dauer_min": round(len(hr) / 60, 1),
           "HF_mean": round(hr.mean(), 1), "HF_max": int(hr.max()),
           "HF_P95": round(hr.quantile(.95), 1), "HF_max_Basis": int(round(hr_max))}
    for z, (lo, hi) in HR_ZONES.items():
        out[z + " [%]"] = round(((hr >= lo * hr_max) & (hr < hi * hr_max)).mean() * 100, 1)
    return out


def compare(paths, game_min=GAME_MIN, align="absolut", anchor="ende", hfmax=None, show=True):
    if align not in ("absolut", "relativ"):
        raise ValueError("align muss 'absolut' oder 'relativ' sein")
    if anchor not in ("ende", "start"):
        raise ValueError("anchor muss 'ende' oder 'start' sein")
    hfmax = hfmax or {}

    full = {os.path.basename(p): load_any(p) for p in paths}

    # Referenzfenster (nur für align="absolut"): Fenster der ersten Datei
    first = next(iter(full.values()))
    ref_bounds = _window_bounds(first, game_min, "relativ", anchor, None)

    cut, rows = {}, []
    for name, d in full.items():
        t0, t1 = _window_bounds(d, game_min, align, anchor, ref_bounds)
        w = d[(d.timestamp >= t0) & (d.timestamp <= t1)].reset_index(drop=True)
        if w.empty:
            print(f"  Hinweis: {name} hat keine Daten im Fenster {t0} – {t1}"
                  + (" (liegen die Aufzeichnungen am selben Tag?)" if align == "absolut" else ""))
            continue
        date = _berlin(d.timestamp.iloc[:1]).iloc[0].strftime("%d.%m.%Y")
        w.attrs.update(t0=t0, date=date)
        cut[name] = w
        hr_max = hfmax.get(name, w["heart_rate"].quantile(.999))   # TODO: echten HF_max eintragen
        rows.append(hr_summary(w, name, date, hr_max))

    if not cut:
        raise ValueError("Kein Spieler hat Daten im Fenster.")

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for name, w in cut.items():
        smooth = w["heart_rate"].rolling(10, center=True, min_periods=1).mean()
        if align == "absolut":
            x, lab = _berlin(w.timestamp), name
        else:
            x = (w.timestamp - w.attrs["t0"]).dt.total_seconds() / 60
            lab = f"{name} ({w.attrs['date']})"
        ax.plot(x, smooth, lw=1.3, label=lab)
    ax.set_ylabel("Herzfrequenz (bpm)")
    if align == "absolut":
        ax.set_title("HF-Verlauf, gleiche Einheit (Uhrzeit)")
    else:
        ax.set_xlabel("Minuten ab " + ("Aufzeichnungsbeginn" if anchor == "start"
                                       else f"Fensterbeginn (letzte {game_min} min)"))
        ax.set_title("HF-Verlauf, Vergleich verschiedener Tage")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    if show:
        plt.show()
    return table, cut


def _parse_hfmax(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[os.path.basename(k)] = float(v)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--align", choices=["absolut", "relativ"], default="absolut")
    ap.add_argument("--anchor", choices=["ende", "start"], default="ende")
    ap.add_argument("--min", type=float, default=GAME_MIN, dest="game_min")
    ap.add_argument("--hfmax", action="append", metavar="DATEI=WERT")
    a = ap.parse_args()
    compare(a.paths, a.game_min, a.align, a.anchor, _parse_hfmax(a.hfmax))