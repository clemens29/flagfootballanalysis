"""
Wie stark verfälscht 1-Hz-Abtastung (Garmin FR 265) die Laufdaten?

Referenz: NFL Big Data Bowl 2027, 10-Hz-Tracking (= "tatsächlich").
Jeder Spielzug (Snap → Play-Ende) wird einmal in 10 Hz ausgewertet und einmal
auf 1 Hz heruntergerechnet (jedes 10. Sample). Verglichen werden pro Play:
Distanz, Top-Speed, Peak-Beschleunigung und Anzahl Antritte (≥ 2 / ≥ 3 m/s²,
wie in sprint_detector.py).

    python src/nfl_reference.py "C:/Users/Anwender/Downloads/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"

Ausgabe in output/nfl_reference/: plays_10hz_vs_1hz.csv, vergleich.csv,
abtastrate_10hz_vs_1hz.png, beispiel_plays/beispiel_play_01..10.png
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

YD_TO_M = 0.9144
STEP = 10                                   # 10 Hz → 1 Hz
POSITIONS = {"WR", "TE", "CB", "DB", "SS", "FS"}   # Positionen mit Flag-Football-Gegenstück
END_EVENTS = {"tackle", "out_of_bounds", "pass_outcome_incomplete", "touchdown",
              "pass_outcome_touchdown", "qb_sack", "qb_slide", "qb_kneel"}
KEY = ["game_id", "play_id", "nfl_id"]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "nfl_reference")


def load(bdb_dir):
    """Tracking aller Saisons laden (je Saison auf Snap → Play-Ende gekürzt),
    nur relevante Positionen, Einheiten in Meter."""
    players = pd.read_csv(os.path.join(bdb_dir, "players.csv"))
    ids = set(players.loc[players["nfl_position"].isin(POSITIONS), "nfl_id"])
    dtypes = {"x": "float32", "y": "float32", "s": "float32", "event": "category"}
    seasons = []
    for season in (2023, 2024, 2025):
        path = os.path.join(bdb_dir, f"game_tracking_{season}.csv")
        parts = [c[c["nfl_id"].isin(ids)] for c in
                 pd.read_csv(path, usecols=KEY + ["time", "x", "y", "s", "event"],
                             dtype=dtypes, chunksize=2_000_000)]
        seasons.append(cut_to_play(pd.concat(parts, ignore_index=True)))
        print(f"  {season} geladen")
    return pd.concat(seasons, ignore_index=True)


def cut_to_play(df):
    """Nur Snap bis Play-Ende behalten, Yards → Meter."""
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(KEY + ["time"])
    snap = df[df["event"] == "ball_snap"].groupby(KEY)["time"].min().rename("t_snap")
    end = df[df["event"].isin(END_EVENTS)].groupby(KEY)["time"].min().rename("t_end")
    df = df.join(snap, on=KEY).join(end, on=KEY)
    keep = df["t_snap"].notna() & (df["time"] >= df["t_snap"]) \
        & (df["t_end"].isna() | (df["time"] <= df["t_end"]))
    df = df[keep].copy()
    df["t"] = (df["time"] - df["t_snap"]).dt.total_seconds().astype("float32")
    df[["x", "y", "s"]] = df[["x", "y", "s"]] * YD_TO_M
    return df[KEY + ["t", "x", "y", "s"]].reset_index(drop=True)


def metrics(df, hz):
    """Kennzahlen pro Spieler-Play."""
    first = df.groupby(KEY).cumcount() == 0
    step = np.hypot(df["x"].diff(), df["y"].diff()).mask(first, 0)
    accel = (df["s"].diff() * hz).mask(first, 0)
    def n_blocks(thr):                      # zusammenhängende Phasen über der Schwelle
        on = accel >= thr
        return on & ~on.shift(fill_value=False).mask(first, False)
    tmp = df[KEY].assign(dist=step, v=df["s"], a=accel, a2=n_blocks(2.0), a3=n_blocks(3.0))
    return tmp.groupby(KEY).agg(distanz_m=("dist", "sum"), vmax_ms=("v", "max"),
                                peak_accel_ms2=("a", "max"),
                                antritte_2=("a2", "sum"), antritte_3=("a3", "sum"))


def plot_example(p10, p1, row, n):
    """Ein Play: Laufweg, Speed und Beschleunigung mit Antritten, 10 Hz vs. 1 Hz."""
    a10 = p10["s"].diff() * 10
    a1 = p1["s"].diff() * 1           # Δv über die vergangene Sekunde
    c10, c1 = "tab:blue", "tab:orange"
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.8))

    # Laufweg, Antritt-Starts (≥ 2 m/s²) als Dreiecke
    ax1.plot(p10["x"], p10["y"], "-", c=c10, label="10 Hz (tatsächlich)")
    ax1.plot(p1["x"], p1["y"], "o-", c=c1, ms=4, label="1 Hz (wie FR 265)")
    ax1.plot(p10["x"].iloc[0], p10["y"].iloc[0], "k*", ms=12, label="Snap")
    for acc, p, c, size in [(a10, p10, c10, 9), (a1, p1, c1, 12)]:
        on = acc >= 2
        start = on & ~on.shift(fill_value=False)
        ax1.plot(p.loc[start.values, "x"], p.loc[start.values, "y"], "^", c=c, ms=size,
                 mec="k", ls="none")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set(xlabel="x [m]", ylabel="y [m]",
            title="Laufweg (▲ = Antritt-Start ≥ 2 m/s²)")
    ax1.legend(fontsize=8)

    # Speed
    ax2.plot(p10["t"], p10["s"], "-", c=c10, label="10 Hz")
    ax2.plot(p1["t"], p1["s"], "o-", c=c1, label="1 Hz")
    ax2.set(xlabel="Zeit seit Snap [s]", ylabel="Speed [m/s]",
            title=f"Speed – v_max {row.vmax_ms_10hz:.1f} vs. {row.vmax_ms_1hz:.1f} m/s")
    ax2.legend(); ax2.grid(alpha=.3)

    # Beschleunigung: 1-Hz-Wert gilt für die ganze vergangene Sekunde → Treppe
    ax3.plot(p10["t"], a10, "-", c=c10, label="10 Hz")
    ax3.step(p1["t"], a1, where="pre", c=c1, lw=2, label="1 Hz")
    ax3.plot(p1["t"], a1, "o", c=c1)
    for thr, ls in [(2, "--"), (3, ":")]:
        ax3.axhline(thr, c="red", ls=ls, lw=1, label=f"Antritt ≥ {thr} m/s²")
    ax3.fill_between(p10["t"], 2, a10, where=a10 >= 2, color=c10, alpha=.2)
    ax3.axhline(0, c="k", lw=.5)
    ax3.set(xlabel="Zeit seit Snap [s]", ylabel="Beschleunigung [m/s²]",
            title=(f"Peak {row.peak_accel_ms2_10hz:.1f} vs. {row.peak_accel_ms2_1hz:.1f} m/s² · "
                   f"Antritte ≥2: {row.antritte_2_10hz:.0f} vs. {row.antritte_2_1hz:.0f}, "
                   f"≥3: {row.antritte_3_10hz:.0f} vs. {row.antritte_3_1hz:.0f}"))
    ax3.legend(fontsize=8); ax3.grid(alpha=.3)

    fig.suptitle(f"Beispiel-Play {n}: game {int(row.game_id)}, play {int(row.play_id)}, "
                 f"Spieler {int(row.nfl_id)} – 10 Hz vs. 1 Hz")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "beispiel_plays")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"beispiel_play_{n:02d}.png"), dpi=130)
    plt.close(fig)


def main(bdb_dir):
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Daten laden …")
    df10 = load(bdb_dir)
    # Gleicher Zeitraum für beide: 10 Hz bis zur letzten vollen Sekunde kürzen,
    # sonst fehlen der 1-Hz-Version die letzten Zehntelsekunden des Plays
    t_end = df10.groupby(KEY)["t"].transform("max").floordiv(1)
    df10 = df10[df10["t"] <= t_end].reset_index(drop=True)
    df1 = df10[df10.groupby(KEY).cumcount() % STEP == 0].reset_index(drop=True)

    m10, m1 = metrics(df10, 10), metrics(df1, 1)
    res = m10.join(m1, lsuffix="_10hz", rsuffix="_1hz").reset_index()
    dauer = df10.groupby(KEY)["t"].max().rename("dauer_s")
    res = res.join(dauer, on=KEY)
    res = res[res["dauer_s"] >= 2.0]                          # sehr kurze Plays raus
    res.round(3).to_csv(os.path.join(OUT_DIR, "plays_10hz_vs_1hz.csv"), index=False)

    # Vergleich: wie viel vom tatsächlichen Wert misst 1 Hz?
    rows = []
    for m in ["distanz_m", "vmax_ms", "peak_accel_ms2", "antritte_2", "antritte_3"]:
        a, b = res[f"{m}_10hz"], res[f"{m}_1hz"]
        rows.append({"kennzahl": m,
                     "median_10hz": a.median(), "median_1hz": b.median(),
                     "summe_1hz_von_10hz_%": 100 * b.sum() / a.sum(),
                     "mittlere_abweichung": (b - a).mean(),
                     "plays_mit_>10%_unterschätzung_%": 100 * (b < 0.9 * a).mean()})
    comp = pd.DataFrame(rows).set_index("kennzahl").round(2)
    comp.to_csv(os.path.join(OUT_DIR, "vergleich.csv"))
    print(f"\n{len(res):,} Spieler-Plays\n")
    with pd.option_context("display.width", 250, "display.max_columns", 10):
        print(comp)

    # Plot 1: 10 Hz vs. 1 Hz je Play
    s = res.sample(min(len(res), 20000), random_state=0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, m, label in zip(axes, ["distanz_m", "vmax_ms", "peak_accel_ms2"],
                            ["Distanz [m]", "Top-Speed [m/s]", "Peak-Beschleunigung [m/s²]"]):
        ax.scatter(s[f"{m}_10hz"], s[f"{m}_1hz"], s=2, alpha=.15)
        lim = [0, s[f"{m}_10hz"].quantile(.995) * 1.05]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlim=lim, ylim=lim, xlabel=f"{label} – 10 Hz (tatsächlich)",
               ylabel=f"{label} – 1 Hz",
               title=f"{label}: 1 Hz misst {comp.loc[m, 'summe_1hz_von_10hz_%']:.0f} %")
        ax.grid(alpha=.3)
    fig.suptitle("Was geht bei 1-Hz-Abtastung verloren? (gestrichelt = perfekte Übereinstimmung)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "abtastrate_10hz_vs_1hz.png"), dpi=150)

    # Plot 2: 10 Beispiel-Plays mit Laufweg, Speed und Beschleunigung
    cand = res[res["dauer_s"].between(4, 8) & (res["peak_accel_ms2_10hz"] >= 3)]
    picks = cand.sample(10, random_state=1)
    i10, i1 = df10.set_index(KEY).sort_index(), df1.set_index(KEY).sort_index()
    for n, (_, row) in enumerate(picks.iterrows(), 1):
        k = tuple(int(row[c]) for c in KEY)
        plot_example(i10.loc[k], i1.loc[k], row, n)

    print(f"\nGespeichert in {os.path.normpath(OUT_DIR)}")


if __name__ == "__main__":
    bdb = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.expanduser("~/Downloads/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027")
    main(bdb)
