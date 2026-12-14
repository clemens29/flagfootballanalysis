allg
- 2 Mitspieler machen mit
- Fitbit Air (nur Herzfrequenz)
-

1. ## Validierung mit 10Hz NFL-Daten:
- 10 Hz Daten auf 1 Hz "heruntergebrochen" (nur jeden 10. Datenpunkt betrachtet)
- ...

2. ## Plays versuchen zu erkennen: Wie werden die Plays erkannt?
// plays.html!
zwei Erkennungsmethoden:
Typ A: Stillstand → Bewegung
1. Spieler steht mindestens 3 Sekunden (Geschwindigkeit unter 0,3 m/s).
2. Spieler beschleunigt (innerhalb von 8 Sekunden erreicht er mindestens 1,6 m/s)
3. gespeichert


Typ B: Antritt aus dem Gehen (mehr als 0.3m/s, falls bisschen bewegt wird)
1. Geschwindigkeit erreicht mindestens 1,9 m/s.
- Damit werden auch Plays erkannt, bei denen der Spieler vor dem Snap nicht komplett stillsteht.


3. ## neue Ende Regel:
- alt: speed < 0.6 * Peak
- neu: Spielzug endet bei 0.8 * Peak, -1s, Ende um 1s vorgezogen da Uhr


4. ## Todos:
- Mitspieler Daten einpflegen
- Video vom Trainingspiel aufnehmen um zu schauen was richtig ist / was nicht? 
- Spielfeld ablaufen? wie genau?