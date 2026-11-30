# Spielzug-Analyse – was gemacht wurde und wie es funktioniert

Diese Datei erklärt alles, was rund um die **Spielzug-Erkennung** entstanden ist: welche Dateien es gibt, was sie tun, wie die Erkennung im Detail arbeitet, wie sie geprüft wurde und welche Entscheidungen warum getroffen wurden.
Die Grundlagen (FIT laden, Glättung, Sprints) stehen in `docs/doku.md`, alle Zahlen zur Prüfung ausführlich in `docs/validierung.md`.

Stand: 23.11.2026

---

## Inhalt

1. [Überblick: was es jetzt gibt](#1-überblick-was-es-jetzt-gibt)
2. [Ausgangslage und Daten](#2-ausgangslage-und-daten)
3. [Was in den Daten zu sehen ist](#3-was-in-den-daten-zu-sehen-ist)
4. [Die Spielzug-Erkennung Schritt für Schritt](#4-die-spielzug-erkennung-schritt-für-schritt)
5. [Pausen und Seitenlinie](#5-pausen-und-seitenlinie)
6. [Routen: Normierung und Routentyp](#6-routen-normierung-und-routentyp)
7. [Stabilitätswert](#7-stabilitätswert)
8. [Belastung](#8-belastung)
9. [Die Ansichten: plays.html und replay.html](#9-die-ansichten-playshtml-und-replayhtml)
10. [Wie die Erkennung geprüft wurde](#10-wie-die-erkennung-geprüft-wurde)
11. [Entwicklungsweg: was wann warum geändert wurde](#11-entwicklungsweg-was-wann-warum-geändert-wurde)
12. [Grenzen und offene Punkte](#12-grenzen-und-offene-punkte)
13. [Befehle zum Nachrechnen](#13-befehle-zum-nachrechnen)
14. [Glossar](#14-glossar)

---

## 1. Überblick: was es jetzt gibt

### Neue und geänderte Dateien

| Datei | Was sie macht |
|---|---|
| `src/play_detector.py` | **Herzstück.** Findet Spielzüge in der Gametime, bestimmt Snap und Ende, Pausen, Route, Stabilität und Belastung; schreibt `output/plays.html` und die CSVs |
| `src/plays_template.html` | Vorlage für `plays.html` (Layout, Diagramme, Interaktion). Wird von `play_detector.py` mit Daten befüllt |
| `src/replay.py` | *geändert:* zeigt jetzt auch die Spielzüge (Liste, Routen auf dem Satellitenbild, „Nur Spielzüge“-Wiedergabe, Sprung aus `plays.html`) |
| `src/nfl_validation.py` | Prüft die Erkennung an NFL-Daten mit bekanntem Snap und Ende |
| `src/stability_check.py` | Prüft an den eigenen Daten, wie stabil die Erkennung ist und ob die Ergebnisse plausibel sind |
| `src/end_rules.py` | Vergleicht verschiedene Regeln für das Spielzug-Ende |
| `src/route_model.py` | Untersucht, wie gut sich der Routentyp aus 1-Hz-Daten überhaupt bestimmen lässt (lernt einen Entscheidungsbaum an NFL-Daten) |
| `src/route_rules.json` | Der gelernte Entscheidungsbaum (im Detektor standardmäßig **aus**) |
| `docs/validierung.md` | Alle Prüfergebnisse mit Tabellen |
| `docs/spielzuege_doku.md` | diese Datei |

### Ausgaben

| Ordner/Datei | Inhalt |
|---|---|
| `output/plays.html` | Interaktive Übersicht aller Spielzüge (im Browser öffnen) |
| `output/replay.html` | Session-Replay, jetzt mit Spielzügen |
| `output/plays/plays_<datum>.csv` | Eine Zeile pro Spielzug mit allen Kennzahlen (Excel: Trennzeichen `;`, Dezimalkomma) |
| `output/nfl_validation/` | Ergebnisse der NFL-Prüfung (Tabellen, Diagramme) |
| `output/validierung/` | Stabilität, Plausibilität, Ende-Regeln |
| `output/route_model/` | Ergebnisse der Routen-Untersuchung |

### Der Ablauf in einem Bild

```
.fit-Datei (1 Hz)
   │  loader.load_fit  – einlesen, Speed bereinigen (siehe doku.md)
   ▼
load_session          – nur letzte 60 min, Positionen in Meter, Feldachsen
   ▼
detect_plays          – Snap finden (Trigger A/B), Ende bestimmen, Mindestweg, Abstand
   ▼
detect_pauses         – Lücken ≥ 150 s ohne Spielzug = Pause/Seitenlinie
   ▼
pro Spielzug:
   normalize_play     – um den Aufstellungspunkt drehen (Drop nach unten)
   classify           – Routentyp (Defense) bzw. classify_offense (Offense)
   stability_scores   – 200 Durchläufe mit veränderten Parametern
   Belastung          – Herzfrequenz, Beschleunigung, Pause bis zum nächsten Snap
   ▼
plays.html + CSV       replay.html (über replay.py)
```

---

## 2. Ausgangslage und Daten

- **Daten:** `data/trainingMonarchs/` – vier Trainingseinheiten (26-10-15, 26-10-22, 26-10-29, 26-11-05), Garmin-Uhr, 1 Messpunkt pro Sekunde.
- **Gametime:** Jeweils die **letzte Stunde** jeder Einheit (`GAME_MIN = 60`). Davor ist Aufwärmen und Drill.
- **Rollen:** 15.10., 29.10., 05.11. **Defense**; 22.10. **Offense**. Hinterlegt in `ROLES` in `play_detector.py`.
- **Platz:** Monarchs-Platz, Mittelpunkt 51,07610° N / 13,74165° O. Die Feld-Längsachse liegt bei **91,2°** (fast Nord–Süd) – derselbe Wert wie in `replay.py` (`FIELDS`).
- **Hinweis:** Die Datei `26-11-05.fit` wurde laut Zeitstempeln am **04.11.** abends aufgenommen. In den Ansichten steht das Datum aus dem Dateinamen.

### Koordinaten

Die GPS-Positionen (Grad) werden in **Meter** um den Platzmittelpunkt umgerechnet (x = Ost, y = Nord) und mit 3 Sekunden leicht geglättet. Zusätzlich gibt es **Feldkoordinaten**:

```
u =  x·cos(91,2°) + y·sin(91,2°)     (entlang der Längsachse)
w = −x·sin(91,2°) + y·cos(91,2°)     (quer dazu)
```

Das ist genau die Drehung, die auch `replay.html` macht – deshalb sind beide Ansichten gleich ausgerichtet (Längsachse waagerecht, Norden rechts).

---

## 3. Was in den Daten zu sehen ist

Bevor irgendetwas erkannt wurde, wurden Speed-Verlauf und Laufwege angeschaut. Drei Beobachtungen haben die ganze Methode geprägt:

1. **Ein Spielzug hat ein festes Muster:** einige Sekunden **Stillstand** (Aufstellung) → kurzer **Antritt** (Drop, Break) → **Gehen/Traben** zurück (~1 m/s) → wieder Stillstand. Ein Zyklus dauert etwa 40–60 s.
2. **Die Uhr meldet 0 m/s, sobald man fast steht** (kleinster Wert über 0 ist ~0,22 m/s). Stillstand ist also gut erkennbar.
3. **Die Uhr glättet den Speed:** Werte bleiben oft 2–4 s gleich (Plateaus) und hinken der echten Bewegung etwa 1 s hinterher. Kurze Stopps vor dem Snap verschwinden deshalb manchmal. Deshalb gibt es einen zweiten Trigger (B) und die Ende-Korrektur um 1 s.

Außerdem: Die Speeds sind niedrig. Ein typischer Spielzug hat einen Top-Speed von nur **~2,8 m/s** (≈ 10 km/h); Laufen zurück erreicht schon ~1,5 m/s. Die Schwellen müssen also relativ niedrig sein, sonst gehen viele Spielzüge verloren.

---

## 4. Die Spielzug-Erkennung Schritt für Schritt

Alles passiert in `detect_plays(df)`. Eingabe ist der Uhr-Speed (`speed_raw`) und die geglätteten Positionen.

### 4.1 Kandidaten finden (wo könnte ein Snap sein?)

**Trigger A – „Stillstand → Antritt“** (der Normalfall)
- Es gibt eine Phase von mindestens **3 s** (`MIN_STILL_S`) mit Speed **< 0,3 m/s** (`STILL_V`).
- Innerhalb von **8 s** (`RISE_WIN_S`) nach dem letzten Stillstand-Punkt erreicht der Speed mindestens **1,6 m/s** (`PEAK_MIN`).
- Snap = letzter Stillstand-Punkt.

**Trigger B – „Antritt aus dem Gehen“** (wenn die Aufstellung nicht ganz ruhig war oder die Uhr den Stopp weggeglättet hat)
- Ein lokaler Speed-Gipfel von mindestens **1,9 m/s** (`BURST_PEAK`),
- der gegenüber dem niedrigsten Wert der **6 s davor** (`BURST_BACK`) um mindestens **1,2 m/s** (`BURST_RISE`) angestiegen ist.
- Snap = dieses Minimum (der späteste Zeitpunkt mit dem niedrigsten Wert).

### 4.2 Ende des Spielzugs

Ab dem Peak wird vorwärts gesucht (`_end_of_play`, Regel `END_MODE = "relativ"`):

- Der Peak wird laufend aktualisiert, falls es noch schneller wird.
- **Ende, sobald der Speed unter 80 % des bisherigen Peaks fällt** (`REL_FACTOR = 0.8`).
- Dann wird das Ende **um 1 s vorgezogen** (`END_LAG_S = 1`), weil die Uhr hinterherhinkt.
- Sicherheitsgrenze: höchstens **14 s** (`MAX_DUR_S`) – greift nur bei ~1 %.

Warum diese Regel? Sie wurde aus 7 Kandidaten gegen echte NFL-Play-Enden ausgewählt (Abschnitt 10.4). Wer nach dem Fang schnell weiterläuft, bleibt über 80 % und der Spielzug läuft weiter – lange Spielzüge sind also möglich.

### 4.3 Filter

- **Mindestweg 5 m** (`PATH_MIN`): Ein Kandidat zählt nur, wenn man sich im Fenster mindestens 5 m bewegt hat. *Wichtig:* Dieser Test nutzt das großzügigere Fenster der alten Ende-Regel („Speed < 60 % Peak und < 1,3 m/s“). So entscheidet die neue Ende-Regel nur, **wo** der Spielzug endet, nicht **ob** es einer ist.
- **Bewertung:** `score = Peak + 0,15 · min(Stillstand, 10)`. Starker Antritt nach langer Ruhe = sehr wahrscheinlich ein Snap.
- **Non-Maximum-Suppression:** Kandidaten werden vom besten zum schlechtesten durchgegangen; ein Kandidat wird verworfen, wenn er sich mit einem schon gewählten überschneidet oder dessen Snap weniger als **20 s** (`MIN_GAP_S`) entfernt ist. So wird jeder Spielzug nur einmal gezählt, auch wenn A und B beide anschlagen.

### 4.4 Parameter auf einen Blick

| Parameter | Wert | Bedeutung |
|---|---|---|
| `GAME_MIN` | 60 | ausgewertete Minuten am Ende |
| `STILL_V` | 0,3 m/s | darunter = Stillstand |
| `MIN_STILL_S` | 3 s | Mindest-Stillstand vor dem Snap (A) |
| `RISE_WIN_S` | 8 s | Zeit bis zum Peak nach dem Stillstand (A) |
| `PEAK_MIN` | 1,6 m/s | Mindest-Peak (A) – **empfindlichster Parameter** |
| `BURST_PEAK` | 1,9 m/s | Mindest-Peak (B) |
| `BURST_RISE` | 1,2 m/s | Mindest-Anstieg (B) |
| `BURST_BACK` | 6 s | Suchfenster für das Minimum (B) |
| `PATH_MIN` | 5 m | Mindest-Laufweg |
| `END_MODE` / `REL_FACTOR` | relativ / 0,8 | Ende bei < 80 % des Peaks |
| `END_LAG_S` | 1 s | Ende vorziehen (Uhr-Verzögerung) |
| `MAX_DUR_S` | 14 s | Obergrenze der Dauer |
| `MIN_GAP_S` | 20 s | Mindestabstand zweier Snaps |
| `PAUSE_MIN_S` | 150 s | Lücke ohne Spielzug = Pause |
| `DROP_REF_M` | 2 m | Strecke, aus der die Drop-Richtung bestimmt wird |
| `BREAK_DEG` | 45° | ab dieser Richtungsänderung zählt ein Break |

### 4.5 Ergebnis auf den eigenen Daten

| Einheit | Rolle | Spielzüge | davon stabil (≥ 90 %) | Pausen |
|---|---|---|---|---|
| 15.10. | Defense | 19 | 10 | 6 |
| 22.10. | Offense | 40 | 28 | 3 |
| 29.10. | Defense | 28 | 22 | 7 |
| 05.11. | Defense | 29 | 14 | 4 |

Spielzugdauer Median **5 s** (meist 4–7 s), Abstand zwischen Snaps Median **57 s**.

---

## 5. Pausen und Seitenlinie

`detect_pauses`: Jede Lücke von mindestens **150 s** ohne Spielzug (auch am Anfang und Ende der Gametime) gilt als Pause bzw. Zeit an der Seitenlinie.

Die Pausen werden **nicht** gebraucht, um Spielzüge auszuschließen – an der Seitenlinie gibt es einfach keinen Stillstand→Antritt-Zyklus. Sie dienen zur Anzeige (graue Flächen) und zur Einteilung in „Drives“ (Spielzüge zwischen zwei Pausen).

---

## 6. Routen: Normierung und Routentyp

### 6.1 Normierung (`normalize_play`)

Damit man Spielzüge vergleichen kann, wird jeder um den **Aufstellungspunkt** (Position beim Snap) gedreht:

1. Position beim Snap = Ursprung (0, 0).
2. Der Punkt, an dem man sich zum ersten Mal **2 m** (`DROP_REF_M`) entfernt hat, gibt die **Richtung der ersten Bewegung** an.
3. Alles wird so gedreht, dass diese Richtung **nach unten** zeigt (Defense: Drop nach hinten).
4. **Offense:** zusätzlich um 180° gedreht, sodass der Stem **nach oben** (upfield) zeigt.

Sicht in der Grafik: Defense schaut Richtung Offense (oben), „rechts“ ist rechts aus Sicht des Spielers. Es wird nur gedreht, nie gespiegelt – links bleibt links.

**Wichtige Annahme:** Die erste Bewegung ist ein Drop. Die Uhr kennt die Line of Scrimmage nicht. Ein Rush/Blitz nach vorne wird deshalb **umgedreht** dargestellt. Laut NFL-Prüfung stimmt die Annahme bei 89 % der Defender ohne Blitz, aber fast nie bei Blitzern.

### 6.2 Routentyp

**Defense (`classify`)**

1. **Langer Sprint (evtl. Drill):** ≥ 25 m Weg, fast gerade (Netto/Weg ≥ 0,85), Peak ≥ 5 m/s. Solche Läufe (z. B. 05.11., Minute 26–32, hin und zurück über den Platz) sind eher ein Sprint-Drill.
2. **Kurz / Position gehalten:** Endpunkt < 3 m vom Start.
3. **Break suchen:** erste Stelle mit mindestens 1 m Drop, an der die Laufrichtung um mehr als **45°** von „nach hinten“ abweicht.
4. Kein Break (oder danach < 2 m Bewegung) → **Drop tief (gerade)**.
5. Sonst Richtung vom Break bis zum Ende:
   - ≤ 45° nach vorne → **Drop + nach vorne**
   - 45–135° → **Drop + Break links/rechts**
   - ≥ 135° (wieder nach hinten) → **Drop tief, versetzt links/rechts**

**Offense (`classify_offense`)** – gleich, aber mit „upfield“:
- kein Break → **Go / gerade tief**
- ≤ 45° → **Stem + diagonal tief links/rechts**
- 45–135° → **Stem + Break links/rechts**
- ≥ 135° → **Stem + zurück (Hitch/Comeback)**

Diese Typen beschreiben, **wie gelaufen wurde** – nicht, welche Route oder Coverage gecallt war. Links/rechts heißt nicht automatisch In/Out, weil die Uhr nicht weiß, wo der Ball liegt.

### 6.3 Gelerntes Routen-Modell (aus)

In `route_model.py` wurde an NFL-Daten untersucht, ob ein gelerntes Modell den Routentyp besser trifft. Ergebnis (Details Abschnitt 10.5): etwas besser als die Regeln, aber auf Amateur-Tempo schlecht übertragbar. Es ist im Detektor eingebaut, aber mit `USE_ROUTE_MODEL = False` ausgeschaltet.

---

## 7. Stabilitätswert

**Frage:** Hängt ein erkannter Spielzug an der genauen Wahl der Schwellen – oder wäre er auch mit etwas anderen Werten gefunden worden?

**Vorgehen** (`stability_scores`):
1. Alle 10 Erkennungs-Parameter (siehe `STAB_PARAMS`) werden **gleichzeitig zufällig um bis zu ±20 %** verändert (ganzzahlige Parameter gerundet).
2. Die Erkennung läuft neu.
3. Für jeden ursprünglichen Spielzug wird geschaut, ob es einen Spielzug mit Snap **≤ 3 s** daneben gibt.
4. Das **200-mal** wiederholt (fester Zufallsstartwert, also reproduzierbar).
5. **Stabilität = Anteil der Durchläufe, in denen der Spielzug wieder gefunden wurde.**

| Stabilität | Bedeutung | Farbe in plays.html |
|---|---|---|
| ≥ 90 % | stabil – hängt kaum an den Schwellen | hell |
| 50–90 % | mittel | gelb |
| < 50 % | wackelig – mit Video prüfen | orange |

Der Wert ersetzt die frühere Daumenregel „sicher/mittel“.

---

## 8. Belastung

Pro Spielzug (alle Werte auch in der CSV):

| Kennzahl | Berechnung |
|---|---|
| `hf_snap` | Herzfrequenz beim Snap |
| `hf_max` | höchste Herzfrequenz vom Snap bis 15 s nach dem Ende |
| `hf_anstieg` | `hf_max − hf_snap` |
| `hf_30s_nach` | Herzfrequenz 30 s nach dem Ende |
| `hf_erholung_30s` | `hf_max − hf_30s_nach` (negativ = steigt noch) |
| `acc_max` | größter Speed-Anstieg von einer Sekunde zur nächsten (m/s²) |
| `pause_bis_naechster_s` | Zeit vom Ende bis zum nächsten Snap |

Pro Einheit (in plays.html, Abschnitt „Belastung“):
- Ø und maximale Herzfrequenz in der Gametime
- Ø HF-Spitze, Ø Anstieg, Ø Erholung je Spielzug
- Zeit in Spielzügen und Laufweg in Spielzügen
- **Arbeit : Pause** = Ø Spielzugdauer : Ø Pause zwischen Spielzügen (nur Pausen < 150 s)
- **Ermüdungs-Satz:** Ø Top-Speed der Spielzüge in der ersten vs. zweiten Hälfte der Gametime; Unterschied < 0,8 km/h gilt als „kein klarer Effekt“
- **Trendlinie:** lineare Regression Top-Speed über die Zeit

Achtung: Die Herzfrequenz misst die Uhr am Handgelenk – sie reagiert einige Sekunden verzögert. Für Trends über die Einheit taugt sie, für einzelne Sekunden nicht.

---

## 9. Die Ansichten: plays.html und replay.html

### 9.1 plays.html (von `play_detector.py` erzeugt)

- **Kopf:** Einheit wählen, Kennzahlen (Spielzüge, davon stabil, Ø Dauer, Ø Laufweg, Top-Speed, Pausenzeit).
- **Großes Feld, zwei Modi:**
  - **Normiert:** alle Routen übereinander um den Aufstellungspunkt (Routenbaum), Linien alle 5 Yards. Der gewählte Spielzug in Speed-Farben, mit Break-Markierung.
  - **Auf dem Feld:** alle Spielzüge an ihrer echten Position, gleiche Ausrichtung wie im Replay.
- **Detail rechts:** Route, Stabilität, Dauer, Top-Speed, Laufweg, Drop- bzw. Stem-Tiefe, Stillstand davor, HF-Werte; Mini-Diagramm Speed + HF ±5 s; kleine Feldkarte; Button **„Im Replay abspielen“**.
- **Gametime im Verlauf:** Speed über 60 min, Snaps als farbige Striche, Pausen grau. Klick wählt den nächsten Spielzug.
- **Belastung:** HF-Verlauf, Top-Speed je Spielzug, Trendlinie, Kennzahlen.
- **Routen-Typen:** Filter-Chips, „nur stabile Spielzüge“, „lange Sprints ausblenden“.
- **Alle Spielzüge:** kleine Karte pro Spielzug mit Stabilitätsbalken.
- **Bedienung:** ←/→ blättert durch die Spielzüge.

### 9.2 replay.html (Änderungen in `replay.py`)

- Für Einheiten aus den Ordnern in `PLAY_FOLDERS` (aktuell `trainingMonarchs`) ruft `replay.py` die Spielzug-Erkennung auf und speichert pro Spielzug: Snap-Zeit, Ende, Nr., Route, Stabilität, Top-Speed.
- **Tab „Spielzüge“** rechts: Klick spielt den Spielzug in 1× ab (4 s davor und danach).
- **Button „Routen“:** alle Spielzüge im Intervall farbig mit #Nummer auf dem Satellitenbild.
- **Button „Nur Spielzüge“:** beim Abspielen wird die Zeit zwischen den Spielzügen übersprungen (3 s Vor- und Nachlauf).
- **Timeline:** Spielzüge als farbige Marken; im Panel steht der laufende Spielzug mit Stabilität.
- **Sprung aus plays.html:** `replay.html#play=<einheit>/<nr>` öffnet direkt den Spielzug. Beide Dateien müssen in `output/` liegen.

---

## 10. Wie die Erkennung geprüft wurde

Ohne Video gibt es für die eigenen Daten keine „Wahrheit“. Deshalb wurde auf drei Wegen geprüft. Alle Zahlen: `docs/validierung.md`.

### 10.1 NFL-Daten mit bekanntem Snap (`nfl_validation.py`)

**Idee:** Im NFL Big Data Bowl 2027 ist für jeden Spielzug der **echte Snap** und das **echte Ende** bekannt (10 Messungen pro Sekunde). Wenn man diese Daten so verschlechtert, dass sie wie die Garmin-Uhr aussehen, kann man messen, wie gut der Detektor ist.

**Problem:** Das NFL-Tracking beginnt erst ~1 s vor dem Snap und hört mit dem Spielzug auf. Deshalb wird jeder Spielzug künstlich eingerahmt:

```
[8 s Aufstellung] + [echter Spielzug] + [2 s Auslaufen + 15 s Rückweg]
```

**Uhr-Simulation:**
- 1 Messung pro Sekunde, zufällig gegen den Snap verschoben
- Speed = Mittel der letzten 2 s (Glättung der Uhr)
- Speed < 0,22 m/s → 0
- GPS-Fehler: langsam driftendes Rauschen mit 1,5 m Standardabweichung (AR(1), ρ = 0,9)

**Varianten:** „still“ (ruhige Aufstellung), „unruhig“ (Tippeln mit 0,3–0,9 m/s), „ideal“ (1 Hz ohne Uhr-Effekte).

**Stichprobe:** ~20 000 Spieler-Spielzüge aus der Saison 2023 (WR, Slot-WR, TE, CB, Slot-CB, Safeties).

**Ergebnisse (still/Uhr):**
- **96,8 %** der Spielzüge gefunden (Defense 95,2 %, Offense 98,3 %), praktisch keine Fehlalarme
- Snap im Median **+0,55 s** zu spät, 90 % der Fehler ≤ 1,3 s
- Ende im Median **−0,1 s**, mittlerer Fehler ~1,1 s
- Unruhige Aufstellung: 91 % gefunden
- Wer kaum läuft (< 2,5 m/s Top-Speed), wird nur zu 20 % gefunden

**Drop-Annahme** aus den echten 10-Hz-Daten: 89 % der Defender ohne Blitz bewegen sich bei Pässen zuerst nach hinten, Blitzer fast nie.

### 10.2 Stabilität (`stability_check.py`)

- **Einzeln:** jeder Parameter um −30/−15/+15/+30 % verändert. Bei ±15 % bleibt die Übereinstimmung mit dem Original sehr hoch (Median-F1 0,99). Empfindlichster Parameter: `PEAK_MIN`.
- **Alle zugleich ±20 %, 200-mal:** Median-F1 0,85; 64 % der Spielzüge werden in ≥ 90 % der Durchläufe gefunden. (Daraus ist der Stabilitätswert in Abschnitt 7 entstanden.)

### 10.3 Plausibilität (`stability_check.py`)

| Kennzahl | eigene Daten | Vergleich |
|---|---|---|
| Abstand zwischen Snaps | Median 57 s | IFAF Flag Play-Clock 25 s; NFL Median 41 s (40-s-Clock) |
| Spielzugdauer | Median 5 s | IFAF: QB hat 7 s zum Werfen, danach kann der Spielzug weiterlaufen |
| Spielzüge pro „Drive“ | Median 3 | IFAF: 4 Downs bis zur Mitte + 4 bis zur Endzone |

Lange „Drives“ (bis 21 Spielzüge) sind kein Widerspruch: Im Training bleibt die Defense über mehrere Angriffsserien auf dem Feld.

### 10.4 Ende-Regel (`end_rules.py`)

7 Regeln an 6 000 NFL-Spielzügen verglichen, einmal mit gehendem (0,8–1,3 m/s), einmal mit trabendem (1,3–2,0 m/s) Rückweg:

| Regel | mittlerer Fehler zum echten Ende | eigene Dauer |
|---|---|---|
| alt: < min(60 % Peak, 1,3 m/s), max. 10 s | 3,0 / 4,4 s | 9 s, 40 % am Limit |
| Abbremsung vorbei | 3,2 / 3,1 s | 7 s |
| adaptiv (persönliches Rückweg-Tempo) | 3,0 / 2,8 s | 8 s |
| relativ 60 % / 70 % / 80 % | 1,8 / 1,6 / 1,2 s (gehen) | 7 / 7 / 6 s |
| **relativ 80 %, −1 s (gewählt)** | **1,1 / 1,2 s** | **5 s, 1 % am Limit** |

### 10.5 Routentyp (`route_model.py`)

- Datensatz: 14 728 erkannte NFL-Spielzüge mit Label (Offense: `route_ran`, Defense: `coverage_assignment`), Spiele getrennt in Training (70 %) und Test (30 %).
- Merkmale aus 6 s ab dem Snap, im selben gedrehten Rahmen wie im Detektor.
- Gütemaß: balanced accuracy (Zufall: 25 % Offense, 33 % Defense).

| | Offense | Defense |
|---|---|---|
| bisherige Regeln | 30 % | – |
| bestes Modell (Random Forest) | 54 % | 49 % |
| übertragbares Modell (nur Form) | 44–46 % | 46 % |
| **mit bekannter Spielrichtung** | **66 %** | **56 %** |

Erkenntnis: Der größte Verlust kommt daher, dass die Uhr die **Spielrichtung** nicht kennt; die Uhr-Ungenauigkeit selbst kostet nur 2–4 Punkte. NFL-Profis laufen etwa doppelt so schnell und weit wie in den eigenen Daten, deshalb überträgt sich das Modell schlecht.

---

## 11. Entwicklungsweg: was wann warum geändert wurde

1. **Erster Ansatz (verworfen):** Spielzug = Antritt über ~2 m/s. → Fand zu wenig, weil viele Defense-Spielzüge nur 1,5–2,5 m/s erreichen.
2. **Trigger A** (Stillstand → Antritt ≥ 1,6 m/s). → Deutlich besser, aber manche klaren Antritte fehlten, weil die Uhr den kurzen Stopp weggeglättet hatte.
3. **Trigger B** (Antritt aus dem Gehen) dazu, plus **Non-Maximum-Suppression** statt „der Reihe nach“. → Vorher blockierte ein schwacher Kandidat einen starken direkt danach.
4. **Routen normiert** auf die erste Bewegung, Routentypen per Break-Winkel; Kategorie **„Langer Sprint (evtl. Drill)“**, nachdem auf dem Feld klar parallele Sprints hin und zurück zu sehen waren.
5. **22.10. als Offense** eingetragen → eigene Routentypen, Stem zeigt nach oben.
6. **Feldmodus, Replay-Anbindung, Belastung** ergänzt.
7. **Validierung** an NFL-Daten, Stabilität, Plausibilität → zeigte: Snap gut, **Ende zu spät** (40 % am 10-s-Limit).
8. **Neue Ende-Regel** (80 % des Peaks, −1 s) aus 7 Kandidaten gewählt. Damit die Erkennung selbst nicht schlechter wird, prüft der Mindestweg weiter das alte Fenster.
9. **Stabilitätswert** statt „sicher/mittel“.
10. **Routen-Modell** untersucht → bleibt aus, weil es sich nicht auf Amateur-Tempo überträgt; Erkenntnis „Spielrichtung ist der Hebel“ dokumentiert.

---

## 12. Grenzen und offene Punkte

- **Keine Ground Truth für die eigenen Daten.** Precision/Recall bei dir sind unbekannt, bis ein Video abgeglichen wird.
- **NFL ≠ Amateur-Flag:** Profis sind schneller. Für langsamere Spieler ist der Recall eher bei ~89 % (Speed-Klasse 2,5–4 m/s) als bei 97 %.
- **Uhr-Modell geschätzt:** Glättung, Nullschwelle, GPS-Fehler und damit auch die 1-s-Korrektur des Endes sind aus den eigenen Daten abgeleitet, nicht kalibriert.
- **Rush/Blitz** wird als Drop dargestellt.
- **Wenig Bewegung** (Zone halten) wird oft nicht als Spielzug erkannt – bewusst, sonst würde Gehen am Rand mitgezählt.
- **Routentyp** ist nur grob bestimmbar.

**Nächste Schritte (Vorschlag):**
1. Spielrichtung pro Halbzeit oder Drive notieren („Endzone Nord“).
2. Videoabgleich einer Einheit (20–30 Snap-Zeiten) → Precision/Recall, `PEAK_MIN` festlegen.
3. FunBowl-Spiele auswerten (zweiter Datensatz, Training vs. Spiel).
4. Methodik in `docs/doku.md` / den Bericht übernehmen, README aktualisieren.

---

## 13. Befehle zum Nachrechnen

Aus dem Projektordner (Windows-Eingabeaufforderung):

```bat
REM Spielzüge erkennen → output/plays.html + output/plays/*.csv
python src/play_detector.py
python src/play_detector.py data/trainingMonarchs/26-11-05.fit

REM Replay neu bauen (enthält dann die Spielzüge)
python src/replay.py

REM Prüfungen (NFL-Ordner anpassen)
set NFL=C:/Users/Anwender/Downloads/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027
python src/nfl_validation.py %NFL% --max-plays 20000
python src/stability_check.py --nfl %NFL%
python src/end_rules.py %NFL% --max-plays 6000
python src/route_model.py %NFL%
python src/route_model.py %NFL% --ablation
```

Laufzeiten etwa: `nfl_validation` ~5 min, `stability_check` ~15 s, `end_rules` ~1 min, `route_model` ~5 min beim ersten Mal (braucht `scikit-learn`, der Datensatz wird danach zwischengespeichert), mit `--ablation` ~15 min.

Parameter ändern: oben in `src/play_detector.py`. Rolle einer neuen Einheit: in `ROLES` eintragen (z. B. `"26-11-12": "Defense"`), sonst steht „Rolle nicht angegeben“ und die Defense-Routentypen werden verwendet.

---

## 14. Glossar

| Begriff | Bedeutung |
|---|---|
| **Snap** | Beginn des Spielzugs (Ball wird gesnappt) |
| **Drop** | Defense bewegt sich nach dem Snap nach hinten in ihre Zone |
| **Stem** | Offense: der erste gerade Teil einer Route nach vorne |
| **Break** | Richtungswechsel in der Route (> 45°) |
| **Gametime** | die letzte Stunde einer Einheit, in der gespielt wird |
| **Trigger A / B** | die zwei Arten, einen Snap zu erkennen (Stillstand → Antritt bzw. Antritt aus dem Gehen) |
| **Non-Maximum-Suppression** | von mehreren überlappenden Kandidaten nur den stärksten behalten |
| **Recall** | Anteil der echten Spielzüge, die gefunden wurden |
| **Precision** | Anteil der gefundenen Spielzüge, die echt sind |
| **F1** | Mittel aus Recall und Precision (harmonisches Mittel), 1 = perfekt |
| **Balanced Accuracy** | Mittel der Trefferquoten je Klasse – fair, wenn Klassen unterschiedlich häufig sind |
| **Monte Carlo** | viele Durchläufe mit zufällig veränderten Werten, um Unsicherheit abzuschätzen |
| **AR(1)-Rauschen** | Zufallsfehler, der von Sekunde zu Sekunde ähnlich bleibt (wie echter GPS-Drift) |
| **IQR** | Interquartilsabstand: Bereich, in dem die mittleren 50 % der Werte liegen |
| **Big Data Bowl** | öffentlicher NFL-Datensatz mit 10-Hz-Tracking aller Spieler |
