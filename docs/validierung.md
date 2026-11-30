# Validierung der Spielzug-Erkennung (ohne Video)

Stand: 23.11.2026 (2. Fassung: neue Ende-Regel) · Skripte: `src/nfl_validation.py`, `src/stability_check.py`, `src/end_rules.py`
Ergebnisse: `output/nfl_validation/`, `output/validierung/`

## Kurzfassung

| Frage | Ergebnis |
|---|---|
| Findet der Detektor Spielzüge, wenn der Snap bekannt ist? (NFL, 1-Hz-Uhr-Simulation) | **96,8 %** der Spieler-Plays (Offense 98,3 %, Defense 95,2 %), praktisch keine Fehlalarme (≤ 0,01 je Play) |
| Wie genau ist der Snap-Zeitpunkt? | Median **+0,55 s** zu spät, 90 % der Fehler ≤ **1,3 s** |
| Wie genau ist das Ende? | **neu:** Median **−0,1 s**, mittlerer Fehler **1,1 s**, 67 % innerhalb ±1 s (vorher: +3,3 s, nur 10 % innerhalb ±1 s) |
| Wenn die Aufstellung nicht ruhig ist (Worst Case) | Recall sinkt auf **91 %** (Defense 88 %), 0,06 Fehlalarme je Play |
| Wer wird nicht gefunden? | Spieler, die sich kaum bewegen: Top-Speed < 2,5 m/s → nur **20 %** Recall; Run-Plays 91 % statt 98 % |
| Stimmt der Routentyp? (Offense, vs. NFL-Charting) | nur **34 %**. Go wird gut erkannt (86 %), Hitch, Post und Corner fast nie. Auch ein gelerntes Modell schafft nur ~45–54 % (balanced); der größte Verlust kommt von der unbekannten Spielrichtung (Abschnitt 5) |
| Stimmt die Annahme „erste Bewegung = Drop“? | **89 %** der nicht-blitzenden Defender bei Pässen, aber **< 1 %** der Blitzer |
| Ist die Erkennung bei den eigenen Daten stabil? | Ein Parameter ±15 %: Median-F1 **0,99**; alle zugleich ±20 %: Median-F1 **0,85**; **64 %** der Spielzüge in ≥ 90 % der Durchläufe gefunden |
| Sind die erkannten Spielzüge plausibel? | Snap-Abstand Median **57 s** (NFL 41 s), plausibel. Dauer **neu** Median **5 s** (IQR 4–7 s), nur 1 % an der Obergrenze (vorher 9 s und 40 % am 10-s-Limit) |

**Fazit:** Den Snap findet der Detektor zuverlässig und auf ~1 s genau, solange der Spieler nach dem Snap wirklich antritt. Mit der neuen Ende-Regel stimmt auch das Spielzug-Ende auf ~1 s. Schwächen bleiben Spieler mit wenig Bewegung und die feine Routen-Einteilung. Blitzer werden als „Drop“ fehlinterpretiert.

## 1 Vergleich mit NFL-Referenz (bekannter Snap)

**Daten:** NFL Big Data Bowl 2027, Saison 2023, zufällige Stichprobe von 19 914 Spieler-Plays. Offense: WR, Slot-WR, TE; Defense: CB, Slot-CB, Safeties. Spielzüge, die durch eine Strafe annulliert wurden, sind ausgeschlossen.

**Problem:** Das NFL-Tracking beginnt erst ~1 s vor dem Snap und endet mit dem Play. Jeder Play wurde deshalb künstlich eingerahmt: 8 s Aufstellung davor; danach 2 s Auslaufen und 15 s Rückweg (0,8–1,3 m/s). Dann wurde er wie mit der Garmin-Uhr aufgezeichnet:

- 1 Hz mit zufälliger Phase zum Snap
- Speed = Mittel der letzten 2 s, unter 0,22 m/s → 0 (wie in den eigenen Daten)
- GPS-Fehler als driftendes Rauschen: AR(1), σ = 1,5 m, ρ = 0,9

| Variante | Recall | Defense | Offense | Fehlalarme/Play | Snap-Fehler Median | \|Fehler\| P90 | Ende-Fehler Median |
|---|---|---|---|---|---|---|---|
| still / ideal (1 Hz ohne Uhr-Effekte) | 94,8 % | 92,3 % | 97,0 % | 0,00 | +0,10 s | 1,10 s | −1,26 s* |
| **still / Uhr** | **96,8 %** | **95,2 %** | **98,3 %** | **0,00** | **+0,55 s** | **1,31 s** | **−0,12 s** |
| unruhig / Uhr | 91,0 % | 87,5 % | 94,2 % | 0,06 | +0,59 s | 1,35 s | −0,10 s |

\* Ohne Uhr-Glättung ist die Korrektur um 1 s (siehe Abschnitt 2) zu viel. Sie ist für die echte Uhr gedacht.

„Unruhig“ heißt: In der Aufstellung wird mit 0,3–0,9 m/s getippelt. Dann greift fast nur noch Trigger B (98 % der Treffer).

**Recall nach Top-Speed (still/Uhr):** < 2,5 m/s: 20 % · 2,5–4 m/s: 89 % · 4–6 m/s: 98,6 % · > 6 m/s: 99,7 %. Wer nach dem Snap kaum läuft (z. B. Zone halten), wird nicht erkannt. Das ist gewollt, weil sonst Gehen am Rand als Spielzug zählen würde, begrenzt aber die Vollständigkeit.

**Routentyp (Offense):** Die NFL-Routen wurden seitenunabhängig auf die Detektor-Klassen abgebildet (GO → gerade tief, HITCH → zurück, IN/OUT/CROSS/SLANT/FLAT → Break seitlich, POST/CORNER → diagonal tief). Übereinstimmung 34 %:

| NFL-Route | GO | IN | OUT | SLANT | CROSS | FLAT | CORNER | HITCH | POST |
|---|---|---|---|---|---|---|---|---|---|
| richtig | 86 % | 59 % | 46 % | 26 % | 24 % | 18 % | 1 % | 1 % | 1 % |

Mit der kürzeren Ende-Regel endet der Spielzug früher. Ein später Break liegt dann oft nicht mehr im Fenster, deshalb wird mehr als „gerade tief“ erkannt (vorher 37 % richtig). Hitch, Post und Corner sind bei 1 Hz und 1,5 m GPS-Fehler ohnehin nicht unterscheidbar.

**Drop-Annahme (Defense, echte 10-Hz-Daten):**

| Gruppe | erste 2 m nach hinten |
|---|---|
| alle | 77,8 % |
| Pass, kein Blitz | 89,0 % |
| Blitz | 0,8 % |
| Run-Plays | 60,3 % |
| Deep Zone (Third/Half/Free) | 93–99 % |
| Man | 91,1 % |

Für Coverage-Defender ist die Annahme gut. Rusher bzw. Blitzer werden durch die Normierung umgedreht dargestellt.

## 2 Ende-Regel (`src/end_rules.py`)

Die ursprüngliche Regel („Speed < min(0,6 · Peak; 1,3 m/s), höchstens 10 s“) beendete den Spielzug erst, wenn man fast ins Gehen kommt. Wer nach dem Flag-Pull weitertrabt, lief bis zur 10-s-Grenze.

Verglichen wurden 7 Regeln: an 6 000 NFL-Plays, jeweils mit gehendem (0,8–1,3 m/s) und trabendem Rückweg (1,3–2,0 m/s), sowie an den eigenen Daten.

| Regel | NFL \|Ende-Fehler\| gehen / traben | innerhalb ±1 s | eigene Dauer Median (IQR) | eigene am Limit |
|---|---|---|---|---|
| alt: fest, max. 10 s | 3,0 / 4,4 s | 10 % | 9 s (7–10) | 40 % |
| Abbremsung vorbei | 3,2 / 3,1 s | 14 / 20 % | 7 s (6–9) | 3 % |
| adaptiv (persönliches Rückweg-Tempo) | 3,0 / 2,8 s | 10 / 18 % | 8 s (6,5–10) | 15 % |
| relativ 0,6 · Peak | 1,8 / 2,3 s | 27 % | 7 s (6–9) | 10 % |
| relativ 0,7 · Peak | 1,6 / 1,8 s | 33 % | 7 s (5–9) | 4 % |
| relativ 0,8 · Peak | 1,2 / 1,4 s | 39 % | 6 s (5–8) | 3 % |
| **relativ 0,8 · Peak, −1 s (neu)** | **1,1 / 1,2 s** | **67 / 57 %** | **5 s (4–7)** | **1 %** |

**Neue Regel:** Der Spielzug endet, sobald der Speed unter 80 % des bisherigen Peaks fällt. Das Ende wird dann um 1 s vorgezogen, weil die Uhr den Speed über etwa 2 s glättet und deshalb nachhinkt. Die Obergrenze liegt jetzt bei 14 s und greift nur noch bei 1 %. Lange Spielzüge (z. B. Lauf nach dem Fang) bleiben also möglich, solange das Tempo hoch bleibt.

Ob ein Antritt überhaupt als Spielzug zählt (Mindestweg 5 m), wird weiter über das großzügige alte Fenster geprüft. Die Erkennung bleibt deshalb fast gleich (NFL-Recall 96,8 %, eigene Daten 116 statt 119 Spielzüge). Nur das Ende wird anders bestimmt.

Einschränkung: Der Abzug von 1 s ist auf das Uhr-Modell (2-s-Glättung) abgestimmt, das aus den eigenen Daten abgeschätzt ist.

## 3 Stabilität (eigene Daten, 4 Einheiten, 116 Spielzüge)

**Ein Parameter verändert, Rest fest (`stabilitaet_einzeln.csv`):**

- **±15 %:** Die Anzahl ändert sich um höchstens 22 %, Median-F1 gegenüber dem Basislauf 0,99.
- **±30 %:** höchstens 30 %, Median-F1 0,99.
- **Empfindlichster Parameter: `PEAK_MIN`** (Mindest-Peak nach Stillstand). Mit −30 % sinkt der F1 auf 0,82.
- Fast unempfindlich sind `STILL_V`, `BURST_RISE`, `BURST_BACK`, `MAX_DUR_S` und `MIN_GAP_S`.

**Monte Carlo, alle Parameter zugleich zufällig ±20 %, 200 Läufe (`stabilitaet_montecarlo.csv`):**

- Spielzüge: Median 117, 90-%-Bereich 91–148
- Median-F1: 0,85
- 64 % der Spielzüge werden in ≥ 90 % der Läufe gefunden, also robust. Nur 6 % werden in < 50 % gefunden.
- Der Stabilitätswert je Spielzug steht in `stabilitaet_je_spielzug.csv`.

## 4 Plausibilität

| Kennzahl | eigene Daten | Referenz |
|---|---|---|
| Snap-zu-Snap im Drive | Median 57 s (IQR 43–94 s) | IFAF Flag Play-Clock 25 s (R 7-1-1b); NFL (BDB 2023, 40-s-Clock): Median 41 s (IQR 37–45 s) |
| Spielzugdauer | **neu:** Median 5 s (IQR 4–7 s), 1 % am Limit 14 s (alt: 9 s, 40 % am Limit 10 s) | IFAF: QB hat 7 s zum Werfen (R 7-1-3g), danach kann der Spielzug weiterlaufen; NFL Snap→Ende Median ~6 s |
| Spielzüge pro Drive | Median 3, max. 21; 6 von 22 Drives > 8 | IFAF: 4 Downs bis zur Mitte + 4 bis zur Endzone (R 5-1-1) |

**Bewertung:**

- **Snap-Abstände:** plausibel. Sie liegen über der Play-Clock, und im Training kommen Huddle und Coaching dazu.
- **Dauer:** mit der neuen Regel plausibel.
- **Drives:** Ein „Drive“ ist hier die Zeit auf dem Feld zwischen zwei Pausen. Im Training bleibt die Defense über mehrere Angriffsserien auf dem Feld. Lange Drives sind deshalb kein Widerspruch zur Downs-Regel.

## 5 Routentyp: Was geht mit 1 Hz überhaupt? (`src/route_model.py`)

**Daten:** 14 728 erkannte NFL-Spieler-Plays (Uhr-Simulation) mit Label. Offense: `route_ran` → gerade tief, seitlich, diagonal tief, zurück. Defense: `coverage_assignment` → Deep Zone, Underneath Zone, Man. Spiele getrennt in Training und Test (70/30).

**Merkmale:** aus einem festen Fenster von 6 s ab dem Snap, im selben Rahmen wie der Detektor (erste Bewegung = Richtung). Zwei Varianten:
- **alle Merkmale:** mit Tempo und Laufweg
- **nur Form:** relativ zum Laufweg plus Winkel, damit das Tempo herausfällt

**Gütemaß:** balanced accuracy (Mittel der Trefferquoten je Klasse). Zufall liegt bei 25 % (Offense) bzw. 33 % (Defense).

| Verfahren | Offense | Defense |
|---|---|---|
| bisherige Regeln (play_detector) | 30 % | – |
| Entscheidungsbaum, alle Merkmale | 49 % | 48 % |
| Random Forest, alle Merkmale | 54 % | 49 % |
| Entscheidungsbaum, nur Form | 44 % | 46 % |
| Random Forest, nur Form | 46 % | 46 % |

**Was kostet die Genauigkeit?** Random Forest, alle Merkmale:

| Variante | Offense | Defense |
|---|---|---|
| Uhr, Rahmen = erste Bewegung (wie eigene Daten) | 54 % | 49 % |
| 1 Hz ideal, Rahmen = erste Bewegung | 58 % | 52 % |
| Uhr, Rahmen = echte Spielrichtung | 66 % | 56 % |
| 1 Hz ideal, Rahmen = echte Spielrichtung | 68 % | 55 % |

**Ergebnis:**
- **Spielrichtung:** Der größte Verlust (~12 Prozentpunkte bei der Offense) entsteht, weil die Uhr die Spielrichtung nicht kennt. Glättung und GPS-Fehler der Uhr kosten nur 2–4 Punkte.
- **Hebel:** Wüsste man pro Drive, in welche Richtung gespielt wird (z. B. Notiz je Halbzeit oder Ableitung aus der Platzausrichtung), wären ~66 % statt ~54 % möglich.
- **Übertragbarkeit:** NFL-Profis laufen etwa doppelt so schnell und weit wie in den eigenen Daten (Top-Speed im Spielzug Median 4,5–5,9 vs. 2,8 m/s, Laufweg in 6 s 14–21 vs. 9 m). Ein auf NFL gelerntes Modell überträgt sich deshalb schlecht. Selbst der Form-Baum ordnet bei den eigenen Offense-Daten 26 von 40 Spielzügen als „zurück“ ein. Das liegt vermutlich daran, dass Amateur-Spielzüge kürzer sind und im 6-s-Fenster schon der Rückweg beginnt.

**Entscheidung:** Das Modell ist im Detektor eingebaut (`USE_ROUTE_MODEL`), aber standardmäßig aus. Angezeigt wird weiter die geometrische Beschreibung (Drop tief, Break links/rechts …). Sie beschreibt, wie gelaufen wurde, nicht welche Route oder Coverage gecallt war.

## Grenzen

- **Künstlicher Rahmen:** Aufstellung und Rückweg sind modelliert. Sie zeigen, wie gut der Detektor einen echten Antritt findet, nicht wie oft er zwischen den Spielzügen fälschlich auslöst.
- **NFL ≠ Amateur-Flag:** Die Profis sind schneller und antrittsstärker. Für langsamere Spieler ist der Recall eher bei den Werten der Speed-Klasse 2,5–4 m/s (89 %) als beim Gesamtwert.
- **Uhr-Modell:** Glättung, Nullschwelle und GPS-Fehler sind aus den eigenen Daten abgeschätzt, nicht gegen eine Referenz kalibriert. Auch die 1-s-Korrektur des Endes hängt daran.
- **Ohne Video:** Precision und Recall auf den eigenen Daten bleiben unbekannt. Stabilität ersetzt keine Ground Truth.

## Nächste Schritte

1. **`PEAK_MIN` gezielt festlegen**, sobald Video da ist (empfindlichster Parameter).
2. ~~„sicher/mittel“ durch den Stabilitätswert ersetzen~~ – erledigt. Jeder Spielzug hat jetzt einen Stabilitätswert (Anteil von 200 Monte-Carlo-Läufen mit ±20 % Parametern), ab 90 % gilt er als stabil.
3. **Spielrichtung erfassen** (pro Halbzeit/Drive), damit die Routen-Erkennung den größten Hebel nutzen kann (Abschnitt 5).
4. **Videoabgleich** für eine Einheit, sobald möglich. Damit lässt sich auch ein Routen-Modell direkt auf Amateur-Daten anlernen.
