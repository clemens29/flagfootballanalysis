"""
nfl_validation.py
-----------------
Objektive Prüfung der Spielzug-Erkennung (play_detector.py) an NFL-Daten mit
bekanntem Snap und bekanntem Play-Ende (Big Data Bowl 2027, 10 Hz).

Problem: Das NFL-Tracking beginnt erst ~1 s vor dem Snap und endet mit dem
Play – die Zeit dazwischen (Huddle, Aufstellung) fehlt. Jeder Spieler-Play
wird deshalb in einen künstlichen Rahmen gesetzt und wie die Garmin-Uhr
aufgezeichnet:

    [Aufstellung PRE_S s] + [echtes Play, 1 Hz] + [Rückweg POST_S s, ~1 m/s]

Aufstellungs-Varianten
    still     – steht ruhig (Speed 0)         → so wie im eigenen Training
    unruhig   – tippelt (0,3–0,9 m/s, ±0,5 m)  → Worst Case, testet Trigger B

Uhr-Simulation („Garmin“)
    1 Hz mit zufälliger Phase zum Snap · Speed = Mittel der letzten 2 s
    (die Uhr glättet) · unter 0,22 m/s → 0 (wie in den eigenen Daten) ·
    GPS-Fehler als langsam driftendes Rauschen (AR(1), σ = GPS_SIGMA_M)
    Zusätzlich „ideal“: 1 Hz ohne Glättung und ohne GPS-Fehler.

Gemessen je Spieler-Play
    Treffer      – ein erkannter Snap liegt ≤ TOL_S s neben dem echten
    Snap-Fehler  – erkannter minus echter Snap (s)
    Fehlalarme   – zusätzliche Erkennungen im selben Ausschnitt
    Ende-Fehler  – erkanntes minus echtes Play-Ende (s)
    Routentyp    – Offense: Vergleich mit route_ran (NFL-Charting)
    Drop-Annahme – Defense: bewegt sich der Spieler zuerst nach hinten?

Verwendung
    python src/nfl_validation.py "C:/Users/Anwender/Downloads/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"
    python src/nfl_validation.py <bdb_dir> --seasons 2023 --max-plays 30000

Ausgabe in output/nfl_validation/
"""
import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import play_detector as pd_  # noqa: E402

YD = 0.9144
KEY = ["game_id", "play_id", "nfl_id"]
END_EVENTS = {"tackle", "out_of_bounds", "pass_outcome_incomplete", "touchdown",
              "pass_outcome_touchdown", "qb_sack", "qb_slide", "qb_kneel",
              "pass_outcome_interception", "fumble_offense_recovered", "safety"}
OFFENSE = {"WR", "SLOT_WR", "TE"}
DEFENSE = {"CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"}

PRE_S = 8            # s Aufstellung vor dem Snap (künstlich)
POST_S = 15          # s Rückweg nach dem Play (künstlich)
TOL_S = 2.0          # Treffer-Toleranz für den Snap
GPS_SIGMA_M = 1.5    # Standardabweichung GPS-Fehler (m)
GPS_RHO = 0.9        # Korrelation des GPS-Fehlers von Sekunde zu Sekunde
ZERO_BELOW = 0.22    # Uhr meldet darunter 0 m/s

# NFL-Routen → Routentypen des Detektors (seitenunabhängig)
ROUTE_MAP = {
    "GO": "gerade tief", "HITCH": "zurück",
    "OUT": "Break seitlich", "IN": "Break seitlich", "CROSS": "Break seitlich",
    "SLANT": "Break seitlich", "FLAT": "Break seitlich", "ANGLE": "Break seitlich",
    "POST": "diagonal tief", "CORNER": "diagonal tief",
}


def det_group(route):
    if route.startswith("Go"):
        return "gerade tief"
    if "zurück" in route:
        return "zurück"
    if "Break" in route:
        return "Break seitlich"
    if "diagonal" in route:
        return "diagonal tief"
    if route.startswith("Kurz"):
        return "kurz"
    return "sonstige"


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "nfl_validation")


# ============================================================
# DATEN
# ============================================================
def load(bdb_dir, seasons, max_plays, seed=0):
    pp = pd.read_csv(os.path.join(bdb_dir, "player_play.csv"),
                     usecols=KEY + ["lined_up_position", "route_ran", "blitzing", "pass_result",
                                    "play_direction", "coverage_assignment",
                                    "team_coverage_man_zone", "play_nullified_by_penalty"])
    pp = pp[pp.lined_up_position.isin(OFFENSE | DEFENSE)]
    pp = pp[pp.play_nullified_by_penalty != "Y"]
    games = pd.read_csv(os.path.join(bdb_dir, "games.csv"), usecols=["game_id", "season"])
    pp = pp.merge(games, on="game_id")
    pp = pp[pp.season.isin(seasons)]
    if max_plays and len(pp) > max_plays:
        pp = pp.sample(max_plays, random_state=seed)
    keys = pd.MultiIndex.from_frame(pp[KEY])

    dtypes = {"x": "float32", "y": "float32", "s": "float32", "event": "category"}
    parts = []
    for season in seasons:
        path = os.path.join(bdb_dir, f"game_tracking_{season}.csv")
        for c in pd.read_csv(path, usecols=KEY + ["time", "x", "y", "s", "event"],
                             dtype=dtypes, chunksize=2_000_000):
            m = pd.MultiIndex.from_frame(c[KEY]).isin(keys)
            if m.any():
                parts.append(c[m])
        print(f"  {season} gelesen")
    tr = pd.concat(parts, ignore_index=True)
    tr["time"] = pd.to_datetime(tr["time"])
    tr = tr.sort_values(KEY + ["time"]).reset_index(drop=True)
    tr[["x", "y", "s"]] = tr[["x", "y", "s"]] * YD
    return tr, pp.set_index(KEY)


# ============================================================
# UHR-SIMULATION
# ============================================================
def simulate(g, rng, variant, garmin=True, post=(0.8, 1.3)):
    """10-Hz-Play → 1-Hz-Sequenz mit Aufstellung und Rückweg.
    Gibt DataFrame (t, speed_raw, x, y) und die echten Zeiten zurück."""
    t = (g["time"] - g["time"].iat[0]).dt.total_seconds().to_numpy()
    ev = g["event"].astype(str).to_numpy()
    snap_i = np.where(ev == "ball_snap")[0]
    if not len(snap_i):
        return None
    t_snap = t[snap_i[0]]
    end_i = np.where(np.isin(ev, list(END_EVENTS)))[0]
    t_end = t[end_i[0]] if len(end_i) else t[-1]
    x10, y10, s10 = g["x"].to_numpy(), g["y"].to_numpy(), g["s"].to_numpy()

    phase = rng.uniform(0, 1)
    tk = np.arange(t[0] + phase, t[-1] + 1e-6, 1.0)
    idx = np.searchsorted(t, tk).clip(0, len(t) - 1)
    if garmin:   # Speed = Mittel der letzten 2 s
        sp = np.array([s10[(t > a - 2.0) & (t <= a)].mean() if ((t > a - 2.0) & (t <= a)).any()
                       else s10[i] for a, i in zip(tk, idx)])
    else:
        sp = s10[idx]
    xs, ys = x10[idx], y10[idx]

    # Aufstellung davor
    n0 = PRE_S
    if variant == "still":
        pre_v = np.zeros(n0)
        pre_x = np.full(n0, xs[0]); pre_y = np.full(n0, ys[0])
    else:   # unruhig
        pre_v = rng.uniform(0.3, 0.9, n0)
        pre_x = xs[0] + rng.uniform(-0.5, 0.5, n0); pre_y = ys[0] + rng.uniform(-0.5, 0.5, n0)
    # Rückweg danach: ~1 m/s in zufällige Richtung
    ang = rng.uniform(0, 2 * np.pi)
    post_v = rng.uniform(post[0], post[1], POST_S)
    post_v[:2] = np.linspace(sp[-1], post_v[2], 4)[1:3]   # 2 s Auslaufen statt Sprung
    d = np.cumsum(post_v)
    post_x = xs[-1] + np.cos(ang) * d; post_y = ys[-1] + np.sin(ang) * d

    T = np.concatenate([tk[0] - np.arange(n0, 0, -1), tk, tk[-1] + np.arange(1, POST_S + 1)])
    V = np.concatenate([pre_v, sp, post_v])
    X = np.concatenate([pre_x, xs, post_x]); Y = np.concatenate([pre_y, ys, post_y])
    if garmin:
        V = np.where(V < ZERO_BELOW, 0.0, V)
        e = np.zeros((len(T), 2)); z = rng.normal(0, GPS_SIGMA_M, 2)
        for k in range(len(T)):
            z = GPS_RHO * z + np.sqrt(1 - GPS_RHO ** 2) * rng.normal(0, GPS_SIGMA_M, 2)
            e[k] = z
        X = X + e[:, 0]; Y = Y + e[:, 1]
    df = pd.DataFrame({"t": T, "speed_raw": V, "x": X, "y": Y})
    # wie load_session: Positionen leicht glätten
    df["x"] = df.x.rolling(3, center=True, min_periods=1).mean()
    df["y"] = df.y.rolling(3, center=True, min_periods=1).mean()
    return df, t_snap, t_end, (t, x10, y10)


def first_move_is_drop(tr10, t_snap, play_direction, dist=2.0):
    """Echte (10-Hz) erste Bewegung nach dem Snap: Richtung des Angriffs = nach hinten
    aus Sicht der Defense. play_direction 'left' ⇒ Angriff Richtung kleines x."""
    t, x, y = tr10
    m = t >= t_snap
    x, y = x[m] - x[m][0], y[m] - y[m][0]
    d = np.hypot(x, y)
    if not (d >= dist).any():
        return None
    k = int(np.argmax(d >= dist))
    attack = -1.0 if play_direction == "left" else 1.0
    return bool(x[k] * attack > 0)


# ============================================================
# AUSWERTUNG
# ============================================================
def evaluate(tr, pp, variants, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    groups = tr.groupby(KEY, sort=False)
    n = len(groups)
    for j, (k, g) in enumerate(groups):
        if k not in pp.index or len(g) < 15:
            continue
        info = pp.loc[k]
        if isinstance(info, pd.DataFrame):
            info = info.iloc[0]
        side = "Offense" if info.lined_up_position in OFFENSE else "Defense"
        drop = None
        for variant, garmin in variants:
            sim = simulate(g, rng, variant, garmin)
            if sim is None:
                break
            df, t_snap, t_end, tr10 = sim
            if drop is None and side == "Defense":
                drop = first_move_is_drop(tr10, t_snap, info.play_direction)
            plays = pd_.detect_plays(df)
            T = df.t.to_numpy()
            # bester Treffer = Erkennung mit kleinstem Snap-Fehler
            errs = [T[q["s"]] + 0.5 - t_snap for q in plays]
            best = int(np.argmin(np.abs(errs))) if plays else None
            hit = best is not None and abs(errs[best]) <= TOL_S
            r = {"game_id": k[0], "play_id": k[1], "nfl_id": k[2],
                 "variante": f"{variant}/{'uhr' if garmin else 'ideal'}",
                 "seite": side, "position": info.lined_up_position,
                 "lauf": "Pass" if isinstance(info.pass_result, str) else "Run",
                 "blitz": bool(info.blitzing) if pd.notna(info.blitzing) else None,
                 "deckung": info.team_coverage_man_zone,
                 "zuordnung": info.coverage_assignment,
                 "route_nfl": info.route_ran,
                 "dauer_echt_s": round(t_end - t_snap, 1),
                 "vmax_ms": round(float(g["s"].max()), 2),
                 "n_erkannt": len(plays), "treffer": hit,
                 "fehlalarme": len(plays) - (1 if hit else 0),
                 "snap_fehler_s": round(errs[best], 2) if hit else None,
                 "ende_fehler_s": round(T[plays[best]["e"]] - t_end, 2) if hit else None,
                 "trigger": plays[best]["typ"] if hit else None,
                 "erste_bewegung_drop": drop}
            if hit:
                q = plays[best]
                nx, ny = pd_.normalize_play(df, q)
                if side == "Offense":
                    rt, _ = pd_.classify_offense(-nx, -ny, q)
                else:
                    rt, _ = pd_.classify(nx, ny, q)
                r["route_erkannt"] = rt
            rows.append(r)
        if j % 5000 == 0:
            print(f"  {j:,}/{n:,}")
    return pd.DataFrame(rows)


def summarize(res):
    out = []
    def block(name, d):
        h = d[d.treffer]
        out.append({
            "gruppe": name, "n": len(d),
            "recall_%": round(100 * d.treffer.mean(), 1),
            "fehlalarme_je_play": round(d.fehlalarme.mean(), 2),
            "snap_fehler_median_s": round(h.snap_fehler_s.median(), 2) if len(h) else None,
            "snap_fehler_abs_p90_s": round(h.snap_fehler_s.abs().quantile(.9), 2) if len(h) else None,
            "ende_fehler_median_s": round(h.ende_fehler_s.median(), 2) if len(h) else None,
            "anteil_trigger_B_%": round(100 * (h.trigger == "B").mean(), 1) if len(h) else None,
        })
    for v, d in res.groupby("variante"):
        block(f"{v} · alle", d)
        for s, dd in d.groupby("seite"):
            block(f"{v} · {s}", dd)
        for s, dd in d.groupby("position"):
            block(f"{v} · {s}", dd)
        for s, dd in d.groupby("lauf"):
            block(f"{v} · {s}", dd)
        dd = d[d.seite == "Defense"]
        for s, d3 in dd.groupby("blitz"):
            block(f"{v} · Defense blitz={s}", d3)
        for lo, hi in [(0, 2.5), (2.5, 4), (4, 6), (6, 99)]:
            block(f"{v} · vmax {lo}–{hi} m/s", d[(d.vmax_ms >= lo) & (d.vmax_ms < hi)])
    return pd.DataFrame(out)


def route_confusion(res, variant):
    d = res[(res.variante == variant) & (res.seite == "Offense") & res.treffer
            & res.route_nfl.isin(ROUTE_MAP)].copy()
    d["soll"] = d.route_nfl.map(ROUTE_MAP)
    d["ist"] = d.route_erkannt.map(det_group)
    cm = pd.crosstab(d.soll, d.ist)
    acc = (d.soll == d.ist).mean()
    by_route = d.groupby("route_nfl").apply(lambda x: pd.Series({
        "n": len(x), "richtig_%": round(100 * (x.soll == x.ist).mean(), 1),
        "häufigste_erkennung": x.ist.value_counts().index[0]}), include_groups=False)
    return cm, acc, by_route


def drop_table(res, variant):
    d = res[(res.variante == variant) & (res.seite == "Defense") & res.erste_bewegung_drop.notna()].copy()
    d["ist_drop"] = d.erste_bewegung_drop.astype(bool)
    def tab(col):
        return d.groupby(col, dropna=False)["ist_drop"].agg(["size", "mean"]).rename(
            columns={"size": "n", "mean": "anteil_drop"})
    d["zuordnung_grob"] = d.zuordnung.fillna("").str.replace(r"_(LEFT|RIGHT|MIDDLE)$", "", regex=True)
    return {"gesamt": d["ist_drop"].mean(), "n": len(d), "blitz": tab("blitz"),
            "position": tab("position"), "zuordnung": tab("zuordnung_grob")}


# ============================================================
# PLOTS
# ============================================================
def plots(res, summ, cm, main_var):
    os.makedirs(OUT_DIR, exist_ok=True)
    # 1 Recall je Variante und Seite
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    piv = res.groupby(["variante", "seite"]).treffer.mean().unstack() * 100
    piv.plot.bar(ax=ax[0], rot=0, color=["#c0392b", "#2c7fb8"]); ax[0].legend(title="", loc="lower right")
    ax[0].set(ylabel="Recall (%)", xlabel="", ylim=(0, 110), title="Gefundene Spielzüge (Snap ±2 s)")
    for c in ax[0].containers:
        ax[0].bar_label(c, fmt="%.0f", fontsize=9)
    ax[0].grid(axis="y", alpha=.3)
    h = res[(res.variante == main_var) & res.treffer]
    ax[1].hist(h.snap_fehler_s, bins=np.arange(-2.25, 2.3, 0.5), color="#2c7fb8", edgecolor="white")
    ax[1].set(xlabel="erkannter − echter Snap (s)", ylabel="Spieler-Plays",
              title=f"Snap-Fehler ({main_var})")
    ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "recall_snapfehler.png"), dpi=140); plt.close(fig)

    # 2 Recall nach Top-Speed
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = [0, 1.5, 2.5, 3.5, 4.5, 6, 8, 12]
    for v, d in res.groupby("variante"):
        r = d.groupby(pd.cut(d.vmax_ms, bins), observed=True).treffer.mean() * 100
        ax.plot([f"{b.left:g}–{b.right:g}" for b in r.index], r.values, "o-", label=v)
    ax.set(xlabel="Top-Speed im Play (m/s, 10 Hz)", ylabel="Recall (%)", ylim=(0, 102),
           title="Wer sich kaum bewegt, wird nicht erkannt")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "recall_nach_speed.png"), dpi=140); plt.close(fig)

    # 3 Routen-Konfusionsmatrix
    if cm is not None and len(cm):
        cmn = cm.div(cm.sum(axis=1), axis=0) * 100
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        im = ax.imshow(cmn.values, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(cmn.columns)), cmn.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(cmn.index)), cmn.index)
        for i in range(cmn.shape[0]):
            for j in range(cmn.shape[1]):
                ax.text(j, i, f"{cmn.values[i, j]:.0f}", ha="center", va="center",
                        color="white" if cmn.values[i, j] > 55 else "black", fontsize=9)
        ax.set(xlabel="vom Detektor erkannt", ylabel="NFL-Charting (route_ran)",
               title="Routentyp Offense – Zeilen-% (1 Hz, Uhr-Simulation)")
        fig.colorbar(im, ax=ax, fraction=.04)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "routen_konfusion.png"), dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bdb_dir", nargs="?",
                    default=os.path.expanduser("~/Downloads/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"))
    ap.add_argument("--seasons", default="2023")
    ap.add_argument("--max-plays", type=int, default=20000)
    a = ap.parse_args()
    seasons = [int(s) for s in a.seasons.split(",")]
    warnings.simplefilter("ignore")
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Daten laden …")
    tr, pp = load(a.bdb_dir, seasons, a.max_plays)
    print(f"  {tr.groupby(KEY).ngroups:,} Spieler-Plays")
    variants = [("still", True), ("unruhig", True), ("still", False)]
    print("Simulation + Erkennung …")
    res = evaluate(tr, pp, variants)
    res.to_csv(os.path.join(OUT_DIR, "plays_ergebnis.csv"), index=False)

    summ = summarize(res)
    summ.to_csv(os.path.join(OUT_DIR, "zusammenfassung.csv"), index=False, sep=";", decimal=",")
    main_var = "still/uhr"
    cm, acc, by_route = route_confusion(res, main_var)
    cm.to_csv(os.path.join(OUT_DIR, "routen_konfusion.csv"), sep=";")
    by_route.to_csv(os.path.join(OUT_DIR, "routen_je_nfl_route.csv"), sep=";", decimal=",")
    dt = drop_table(res, main_var)
    with open(os.path.join(OUT_DIR, "drop_annahme.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Defender, deren erste 2 m nach hinten gehen: {100*dt['gesamt']:.1f} % (n={dt['n']})\n\n")
        for k in ("blitz", "position", "zuordnung"):
            fh.write(f"--- nach {k} ---\n{dt[k].round(3).to_string()}\n\n")
    plots(res, summ, cm, main_var)

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 80):
        print(summ.to_string(index=False))
        print(f"\nRoutentyp richtig (Offense, {main_var}): {100*acc:.1f} %")
        print(by_route.to_string())
        print(f"\nDrop-Annahme: {100*dt['gesamt']:.1f} % der Defender bewegen sich zuerst nach hinten")
        print(dt["blitz"]); print(dt["position"])
    print(f"\nGespeichert in {os.path.normpath(OUT_DIR)}")


if __name__ == "__main__":
    main()
