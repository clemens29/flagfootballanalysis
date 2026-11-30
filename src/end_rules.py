"""
end_rules.py
------------
Welche Regel erkennt das Spielzug-Ende am besten?

Getestet werden die Ende-Regeln aus play_detector._end_of_play
(fest / relativ / abbremsung / adaptiv), siehe CONFIGS:

  NFL   – echtes Play-Ende (Tackle, Aus, unvollständiger Pass, TD …) ist
          bekannt. Nach dem Play wird einmal gegangen (0,8–1,3 m/s) und einmal
          getrabt (1,3–2,0 m/s) – das Rückweg-Tempo ist die große Unbekannte.
  Eigene Daten – Dauer-Verteilung und wie oft die Obergrenze erreicht wird.

    python src/end_rules.py "<Big-Data-Bowl-Ordner>" [--max-plays 6000]

Ausgabe: output/validierung/ende_regeln.csv, ende_regeln.png
"""
import os, sys, glob, argparse, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import play_detector as P          # noqa: E402
import nfl_validation as N         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "validierung")
# (Bezeichnung, END_MODE, REL_FACTOR, END_LAG_S, MAX_DUR_S)
CONFIGS = [
    ("alt: fest, 10 s", "fest", 0.7, 0, 10),
    ("abbremsung", "abbremsung", 0.7, 0, 14),
    ("adaptiv", "adaptiv", 0.7, 0, 14),
    ("relativ 0,6", "relativ", 0.6, 0, 14),
    ("relativ 0,7", "relativ", 0.7, 0, 14),
    ("relativ 0,8", "relativ", 0.8, 0, 14),
    ("relativ 0,8 −1 s (neu)", "relativ", 0.8, 1, 14),
]
POSTS = {"Rückweg gehen": (0.8, 1.3), "Rückweg traben": (1.3, 2.0)}


def with_params(cfg, fn):
    names = ("END_MODE", "REL_FACTOR", "END_LAG_S", "MAX_DUR_S")
    old = [getattr(P, n) for n in names]
    for n, v in zip(names, cfg[1:]):
        setattr(P, n, v)
    try:
        return fn()
    finally:
        for n, v in zip(names, old):
            setattr(P, n, v)


def nfl_eval(tr, pp):
    rng = np.random.default_rng(1)
    rows = []
    for k, g in tr.groupby(N.KEY, sort=False):
        if k not in pp.index or len(g) < 15:
            continue
        info = pp.loc[k]
        info = info.iloc[0] if isinstance(info, pd.DataFrame) else info
        side = "Offense" if info.lined_up_position in N.OFFENSE else "Defense"
        for post_name, post in POSTS.items():
            sim = N.simulate(g, rng, "still", True, post=post)
            if sim is None:
                break
            df, t_snap, t_end, _ = sim
            T = df.t.to_numpy()
            for cfg in CONFIGS:
                    cap = cfg[4]
                    plays = with_params(cfg, lambda: P.detect_plays(df))
                    errs = [T[q["s"]] + 0.5 - t_snap for q in plays]
                    if not plays or min(map(abs, errs)) > N.TOL_S:
                        rows.append({"rückweg": post_name, "regel": cfg[0], "treffer": False})
                        continue
                    q = plays[int(np.argmin(np.abs(errs)))]
                    r = {"rückweg": post_name, "regel": cfg[0], "treffer": True,
                         "ende_fehler_s": T[q["e"]] - t_end, "am_limit": q["e"] - q["s"] >= cap}
                    if side == "Offense" and info.route_ran in N.ROUTE_MAP:
                        nx, ny = P.normalize_play(df, q)
                        rt, _ = P.classify_offense(-nx, -ny, q)
                        r["route_richtig"] = N.det_group(rt) == N.ROUTE_MAP[info.route_ran]
                    rows.append(r)
    return pd.DataFrame(rows)


def own_eval(files):
    sess = {os.path.basename(f)[:8]: P.load_session(f) for f in files}
    rows = []
    for cfg in CONFIGS:
            cap = cfg[4]
            durs, n = [], 0
            for d in sess.values():
                pl = with_params(cfg, lambda: P.detect_plays(d))
                n += len(pl); durs += [q["e"] - q["s"] for q in pl]
            durs = np.array(durs)
            rows.append({"regel": cfg[0], "spielzüge": n,
                         "dauer_median_s": np.median(durs), "dauer_p25": np.percentile(durs, 25),
                         "dauer_p75": np.percentile(durs, 75),
                         "am_limit_%": round(100 * np.mean(durs >= cap), 1)})
    return pd.DataFrame(rows), sess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bdb_dir")
    ap.add_argument("--max-plays", type=int, default=6000)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "trainingMonarchs"))
    a = ap.parse_args()
    warnings.simplefilter("ignore"); os.makedirs(OUT, exist_ok=True)

    print("NFL laden …")
    tr, pp = N.load(a.bdb_dir, [2023], a.max_plays, seed=7)
    res = nfl_eval(tr, pp)
    h = res[res.treffer]
    nfl = (h.groupby(["rückweg", "regel"], sort=False)
             .agg(ende_fehler_median_s=("ende_fehler_s", "median"),
                  ende_fehler_mae_s=("ende_fehler_s", lambda x: x.abs().mean()),
                  ende_innerhalb_1s_pct=("ende_fehler_s", lambda x: 100 * (x.abs() <= 1).mean()),
                  am_limit_pct=("am_limit", lambda x: 100 * x.mean()),
                  route_richtig_pct=("route_richtig", lambda x: 100 * x.dropna().astype(bool).mean()))
             .join(res.groupby(["rückweg", "regel"], sort=False).treffer.mean().mul(100).rename("recall_pct"))
             .round(2).reset_index())
    own, sess = own_eval(sorted(glob.glob(os.path.join(a.data, "*.fit"))))
    nfl.to_csv(os.path.join(OUT, "ende_regeln_nfl.csv"), index=False, sep=";", decimal=",")
    own.round(2).to_csv(os.path.join(OUT, "ende_regeln_eigen.csv"), index=False, sep=";", decimal=",")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(nfl.to_string(index=False)); print(); print(own.round(2).to_string(index=False))

    # Plot: Ende-Fehler je Regel (NFL, beide Rückweg-Tempi) + Dauer eigene Daten
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    labels = [c[0].replace(", ", "\n").replace(" −", "\n−") for c in CONFIGS]
    for i, (pn, c) in enumerate(zip(POSTS, ["#2c7fb8", "#d95f0e"])):
        vals = [h[(h.rückweg == pn) & (h.regel == c[0])].ende_fehler_s.abs().mean() for c in CONFIGS]
        ax[0].bar(np.arange(len(labels)) + (i - .5) * .4, vals, .4, label=pn, color=c)
    ax[0].set_xticks(range(len(labels)), labels, fontsize=8)
    ax[0].set(ylabel="mittlerer |Ende-Fehler| (s)", title="NFL: Abstand zum echten Play-Ende")
    ax[0].legend(); ax[0].grid(axis="y", alpha=.3)
    data = []
    for c in CONFIGS:
        dd = []
        for d in sess.values():
            dd += [q["e"] - q["s"] for q in with_params(c, lambda: P.detect_plays(d))]
        data.append(dd)
    ax[1].boxplot(data, tick_labels=labels)
    ax[1].axhline(7, c="r", ls="--", lw=1, label="IFAF Wurfzeit 7 s")
    ax[1].set(ylabel="Dauer (s)", title="Eigene Daten: erkannte Spielzugdauer"); ax[1].legend()
    ax[1].tick_params(axis="x", labelsize=8); ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ende_regeln.png"), dpi=140)
    print(f"\nGespeichert in {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
