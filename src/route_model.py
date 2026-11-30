"""
route_model.py
--------------
Routentyp aus 1-Hz-Daten: Was ist überhaupt möglich – und mit welcher Regel?

Datengrundlage: NFL Big Data Bowl 2027 (Saison 2023). Jeder Spieler-Play wird
wie in nfl_validation.py als Garmin-Uhr simuliert (1 Hz, 2-s-Glättung,
GPS-Fehler) und mit play_detector.detect_plays erkannt. Aus dem erkannten
Snap wird ein festes Fenster von WINDOW_S Sekunden genommen (unabhängig vom
erkannten Spielzug-Ende) und genauso normiert wie im Detektor: die ersten
2 m Bewegung zeigen „nach vorne“ (Offense) bzw. „nach hinten“ (Defense).

Ziel-Klassen
  Offense (route_ran):        gerade tief · seitlich · diagonal tief · zurück
  Defense (coverage_assignment): Deep Zone · Underneath Zone · Man

Verglichen werden
  regel_alt  – Regeln aus play_detector (classify / classify_offense) auf dem
               erkannten Spielzug
  regel_fenster – dieselben Regeln, aber auf dem festen Fenster
  baum       – kleiner Entscheidungsbaum (Tiefe ≤ TREE_DEPTH), als lesbare
               Regeln exportiert → kann ohne scikit-learn im Detektor laufen
  forest     – Random Forest (Obergrenze dessen, was die Merkmale hergeben)
  jeweils mit allen Merkmalen (inkl. Tempo/Laufweg) und nur mit der Form
  (relativ zum Laufweg, Winkel). Exportiert wird der Form-Baum, weil
  NFL-Profis etwa doppelt so schnell und weit laufen wie Amateure.
Validierung: Spiele getrennt in Trainings- und Testspiele (70/30), damit kein
Spiel in beiden Teilen vorkommt.

    python src/route_model.py "<Big-Data-Bowl-Ordner>" [--max-plays 30000]

Ausgabe: output/route_model/ (Kennzahlen, Konfusionsmatrizen, Regeln),
         src/route_rules.json (Baum-Regeln für play_detector)
"""
import os, sys, json, argparse, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import play_detector as P          # noqa: E402
import nfl_validation as N         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "route_model")
RULES_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_rules.json")
WINDOW_S = 6
TREE_DEPTH = 4

OFF_MAP = {"GO": "gerade tief", "HITCH": "zurück", "OUT": "seitlich", "IN": "seitlich",
           "CROSS": "seitlich", "SLANT": "seitlich", "FLAT": "seitlich", "ANGLE": "seitlich",
           "POST": "diagonal tief", "CORNER": "diagonal tief"}
DEF_MAP = {"DEEP_THIRD": "Deep Zone", "DEEP_HALF": "Deep Zone", "DEEP_FREE": "Deep Zone",
           "QUARTERS_INSIDE": "Deep Zone", "QUARTERS_OUTSIDE": "Deep Zone", "PREVENT": "Deep Zone",
           "CURL_FLAT": "Underneath Zone", "FLAT": "Underneath Zone", "HOOK_CURL": "Underneath Zone",
           "HOLE": "Underneath Zone", "MAN": "Man"}
OLD_TO_OFF = {"gerade tief": "gerade tief", "Break seitlich": "seitlich",
              "diagonal tief": "diagonal tief", "zurück": "zurück"}


# ============================================================
# MERKMALE (identisch für NFL und eigene Daten)
# ============================================================
# alle Merkmale – enthalten Tempo und Laufweg (NFL-Profis laufen ~2× so schnell
# und weit wie Amateure → nicht übertragbar, nur als Obergrenze)
FEATURES_ALL = ["tiefe_max", "tiefe_ende", "seite_ende", "seite_max", "weg", "gerade",
                "winkel_ende", "winkel_2_6", "tiefe_3s", "seite_3s", "v_max", "t_vmax", "v_ende"]
# nur Form (relativ zum Laufweg, Winkel) – das nutzt der Detektor
FEATURES_FORM = ["tiefe_ende_rel", "seite_ende_rel", "tiefe_max_rel", "seite_max_rel",
                 "tiefe_3s_rel", "seite_3s_rel", "gerade", "winkel_ende", "winkel_2_6", "t_vmax"]
FEATURES = FEATURES_ALL


def add_rel(ds):
    """Form-Merkmale aus einem älteren Datensatz-Cache nachrechnen."""
    for c in ["tiefe_ende", "seite_ende", "tiefe_max", "seite_max", "tiefe_3s", "seite_3s"]:
        if c + "_rel" not in ds:
            ds[c + "_rel"] = ds[c] / ds.weg
    return ds


def window_features(df, s, side, window=WINDOW_S, attack=None):
    """Siehe play_detector.route_features (gleiche Merkmale für NFL und eigene Daten)."""
    return P.route_features(df, s, window, attack)


# ============================================================
# DATENSATZ
# ============================================================
def build(bdb_dir, max_plays, seed=3, garmin=True, frame="erste_bewegung"):
    tr, pp = N.load(bdb_dir, [2023], max_plays, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in tr.groupby(N.KEY, sort=False):
        if k not in pp.index or len(g) < 15:
            continue
        info = pp.loc[k]
        info = info.iloc[0] if isinstance(info, pd.DataFrame) else info
        side = "Offense" if info.lined_up_position in N.OFFENSE else "Defense"
        if side == "Offense":
            label = OFF_MAP.get(info.route_ran)
        else:
            ca = str(info.coverage_assignment)
            for suf in ("_LEFT", "_RIGHT", "_MIDDLE"):
                ca = ca.removesuffix(suf)
            label = DEF_MAP.get(ca)
        if label is None:
            continue
        sim = N.simulate(g, rng, "still", garmin)
        if sim is None:
            continue
        df, t_snap, t_end, _ = sim
        T = df.t.to_numpy()
        plays = P.detect_plays(df)
        errs = [T[q["s"]] + 0.5 - t_snap for q in plays]
        if not plays or min(map(abs, errs)) > N.TOL_S:
            continue
        q = plays[int(np.argmin(np.abs(errs)))]
        attack = (-1.0 if info.play_direction == "left" else 1.0) if frame == "feld" else None
        f = window_features(df, q["s"], side, attack=attack)
        # alte Regel auf dem erkannten Spielzug und auf dem festen Fenster
        nx, ny = P.normalize_play(df, q)
        q6 = {**q, "e": min(len(df) - 1, q["s"] + WINDOW_S)}
        nx6, ny6 = P.normalize_play(df, q6)
        if side == "Offense":
            old = N.det_group(P.classify_offense(-nx, -ny, q)[0])
            old6 = N.det_group(P.classify_offense(-nx6, -ny6, q6)[0])
        else:
            old = P.classify(nx, ny, q)[0]; old6 = P.classify(nx6, ny6, q6)[0]
        rows.append({"game_id": k[0], "seite": side, "klasse": label,
                     "route_nfl": info.route_ran if side == "Offense" else info.coverage_assignment,
                     "regel_alt": old, "regel_fenster": old6, **f})
    return pd.DataFrame(rows)


# ============================================================
# MODELLE
# ============================================================
def tree_to_rules(tree, feats, classes):
    """sklearn-Baum → verschachteltes dict (JSON), ohne sklearn auswertbar."""
    t = tree.tree_
    def node(i):
        if t.children_left[i] == -1:
            cnt = t.value[i][0]
            return {"klasse": classes[int(np.argmax(cnt))],
                    "anteil": round(float(cnt.max() / cnt.sum()), 3), "n": int(t.n_node_samples[i])}
        return {"merkmal": feats[t.feature[i]], "schwelle": round(float(t.threshold[i]), 3),
                "links": node(t.children_left[i]), "rechts": node(t.children_right[i])}
    return node(0)


def rules_text(n, ind=""):
    if "klasse" in n:
        return f"{ind}→ {n['klasse']}  ({n['anteil']:.0%} von {n['n']})\n"
    return (f"{ind}wenn {n['merkmal']} ≤ {n['schwelle']}:\n" + rules_text(n["links"], ind + "    ")
            + f"{ind}sonst:\n" + rules_text(n["rechts"], ind + "    "))


def evaluate(ds, side, feats=None):
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    d = ds[ds.seite == side].reset_index(drop=True)
    games = np.sort(d.game_id.unique())
    rng = np.random.default_rng(0); rng.shuffle(games)
    test_g = set(games[: int(len(games) * 0.3)])
    te = d.game_id.isin(test_g)
    feats = feats or FEATURES
    X, y = d[feats].to_numpy(), d.klasse.to_numpy()
    classes = sorted(d.klasse.unique())
    res, cms = {}, {}
    tree = DecisionTreeClassifier(max_depth=TREE_DEPTH, min_samples_leaf=40,
                                  class_weight="balanced", random_state=0).fit(X[~te], y[~te])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                n_jobs=-1, random_state=0).fit(X[~te], y[~te])
    preds = {"baum": tree.predict(X[te]), "forest": rf.predict(X[te])}
    if side == "Offense":
        preds["regel_alt"] = d.regel_alt[te].map(OLD_TO_OFF).fillna("sonstige").to_numpy()
        preds["regel_fenster"] = d.regel_fenster[te].map(OLD_TO_OFF).fillna("sonstige").to_numpy()
    preds["häufigste Klasse"] = np.full(te.sum(), pd.Series(y[~te]).mode()[0])
    for name, p in preds.items():
        res[name] = {"genauigkeit_%": round(100 * accuracy_score(y[te], p), 1),
                     "balanced_%": round(100 * balanced_accuracy_score(y[te], p), 1)}
        cms[name] = pd.DataFrame(confusion_matrix(y[te], p, labels=classes), index=classes, columns=classes)
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
    return (pd.DataFrame(res).T, cms, tree_to_rules(tree, feats, list(tree.classes_)), imp,
            int((~te).sum()), int(te.sum()), pd.Series(y).value_counts())


def plot_cm(cm, title, path):
    cmn = cm.div(cm.sum(axis=1).replace(0, 1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.imshow(cmn.values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(cmn.columns)), cmn.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(cmn.index)), cmn.index)
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            ax.text(j, i, f"{cmn.values[i, j]:.0f}", ha="center", va="center",
                    color="white" if cmn.values[i, j] > 55 else "black")
    ax.set(xlabel="erkannt", ylabel="NFL (Wahrheit)", title=title)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bdb_dir")
    ap.add_argument("--max-plays", type=int, default=30000)
    ap.add_argument("--ablation", action="store_true",
                    help="zusätzlich: Was kostet die Uhr, was die unbekannte Spielrichtung?")
    a = ap.parse_args()
    warnings.simplefilter("ignore"); os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "datensatz.csv.gz")
    if os.path.exists(cache):
        ds = pd.read_csv(cache)
    else:
        print("Datensatz bauen …")
        ds = build(a.bdb_dir, a.max_plays)
        ds.to_csv(cache, index=False)
    ds = add_rel(ds)
    print(f"  {len(ds):,} erkannte Spieler-Plays mit Label")

    rules, summary = {}, []
    for side in ("Offense", "Defense"):
        res_all = evaluate(ds, side, FEATURES_ALL)[0]
        res, cms, tree_rules, imp, ntr, nte, counts = evaluate(ds, side, FEATURES_FORM)
        rules[side] = tree_rules
        res = pd.concat([res_all.loc[["baum", "forest"]].rename(index=lambda i: i + " (alle Merkmale)"),
                         res.rename(index=lambda i: i + " (nur Form)" if i in ("baum", "forest") else i)])
        res.insert(0, "seite", side); summary.append(res)
        for name, cm in cms.items():
            cm.to_csv(os.path.join(OUT, f"konfusion_{side}_{name.replace(' ', '_')}.csv"), sep=";")
        plot_cm(cms["baum"], f"{side}: Entscheidungsbaum, nur Form (Tiefe {TREE_DEPTH})",
                os.path.join(OUT, f"konfusion_{side}_baum.png"))
        if "regel_alt" in cms:
            plot_cm(cms["regel_alt"], f"{side}: bisherige Regeln", os.path.join(OUT, f"konfusion_{side}_regel_alt.png"))
        with open(os.path.join(OUT, f"regeln_{side}.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"{side} – Training {ntr}, Test {nte}\nKlassen: {counts.to_dict()}\n\n")
            fh.write(rules_text(tree_rules)); fh.write("\nMerkmals-Wichtigkeit (Random Forest):\n")
            fh.write(imp.round(3).to_string())
        print(f"\n=== {side} (Training {ntr}, Test {nte}) ===\n{res.to_string()}\n")
        print(rules_text(tree_rules))
    pd.concat(summary).to_csv(os.path.join(OUT, "genauigkeit.csv"), sep=";", decimal=",")

    if a.ablation:
        rows = []
        for label, garmin, frame in [("Uhr · Rahmen = erste Bewegung (wie eigene Daten)", True, "erste_bewegung"),
                                     ("1 Hz ideal · Rahmen = erste Bewegung", False, "erste_bewegung"),
                                     ("1 Hz ideal · Rahmen = echte Spielrichtung", False, "feld"),
                                     ("Uhr · Rahmen = echte Spielrichtung", True, "feld")]:
            dsa = ds if (garmin and frame == "erste_bewegung") else build(a.bdb_dir, a.max_plays, garmin=garmin, frame=frame)
            for side in ("Offense", "Defense"):
                r = evaluate(add_rel(dsa), side, FEATURES_ALL)[0]
                rows.append({"variante": label, "seite": side,
                             "forest_balanced_%": r.loc["forest", "balanced_%"],
                             "baum_balanced_%": r.loc["baum", "balanced_%"],
                             "forest_genauigkeit_%": r.loc["forest", "genauigkeit_%"]})
            print(rows[-2:])
        ab = pd.DataFrame(rows)
        ab.to_csv(os.path.join(OUT, "ablation.csv"), index=False, sep=";", decimal=",")
        print(ab.to_string(index=False))
    with open(RULES_JSON, "w", encoding="utf-8") as fh:
        json.dump({"fenster_s": WINDOW_S, "merkmale": FEATURES_FORM, **rules}, fh, ensure_ascii=False, indent=1)
    print(f"Regeln → {RULES_JSON}\nGespeichert in {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
