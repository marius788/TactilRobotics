# Projekt: Einem Roboter das Greifen mit Gefühl beibringen

Kurs: **Tactile Robotics**, Teamprojekt **Track 3** (Xense UMI Datensammlung + Imitation Learning / VLA Policy).

> Punkte mit **OFFEN** hat das Team noch nicht entschieden. Bitte ausfüllen, sobald klar.

## Worum geht es?

Wir zeigen einem Roboter eine Aufgabe vor, statt sie ihm einzuprogrammieren.
Ein Mensch macht die Bewegung mit einem Handgreifer vor, wir zeichnen dabei alles auf,
und ein neuronales Netz lernt daraus, die Bewegung nachzumachen. Das nennt man **Imitation Learning**.

Das Besondere: Unser Greifer **fühlt**. Neben der Kamera hat er taktile Sensoren in den Fingern.
Damit soll der Roboter nicht nur sehen, wo ein Objekt ist, sondern auch spüren, ob er es richtig gegriffen hat
und wie fest er drückt.

## Die Hardware

### Xense UMI (zum Vormachen)
- **UMI** = Universal Manipulation Interface. Ein Greifer, den man **in der Hand hält**, statt einen Roboter zu steuern.
  Die Idee stammt von der Stanford/Columbia-Gruppe (Chi et al., 2024). Damit kann man schnell und überall Demonstrationen sammeln.
- **Kamera** am Greifer (Sicht "aus dem Handgelenk").
- **Xense Taktilsensoren** in den Fingern. Das sind optische Tastsensoren: Eine kleine Kamera filmt eine weiche Gel-Oberfläche von innen.
  Drückt ein Objekt dagegen, verformt sich das Gel, und man sieht im Bild Form, Lage und Stärke des Kontakts.
- **Greiferöffnung**: wie weit die Finger offen sind.
- **Pose** des Greifers (Position und Drehung im Raum), z. B. über SLAM aus dem Kamerabild oder über Tracking.

### Roboter (zum Ausführen)
- Ein Roboterarm, auf den **derselbe Greifer** mit derselben Kamera und denselben Sensoren montiert wird.
  Weil der Roboter dann "dasselbe sieht und fühlt" wie bei der Aufnahme, lässt sich die gelernte Policy übertragen.
- Stand Team-Chat: Das UMI wird bisher nur zum Datensammeln genutzt. Zielplattform für Training und Transfer ist
  wahrscheinlich der **X-Trainer** (noch nicht eingerichtet). Parallel macht das Team Reinforcement Learning auf einem
  **LeRobot SO-101**-Arm, der direkt im LeRobot-v3-Format aufnimmt.
- **OFFEN:** Bestätigen, auf welchem Arm die UMI-Policy am Ende laufen soll und wie der Greifer dort montiert wird.
- Vermutetes Xense-Gerät: **XTAC UMI G1** (noch nicht bestätigt). Laut Hersteller: Fisheye-Kamera 1080p mit 60 Hz,
  2 Taktilsensoren 640x480 mit 120 Hz, IMU 200 Hz, Greiferöffnung 0 bis 150 mm.

## Was bringen wir ihm bei?

Eine Greif- bzw. Manipulationsaufgabe, bei der Tastsinn hilft, zum Beispiel:
- ein empfindliches oder weiches Objekt greifen, ohne es zu zerdrücken
- ein Objekt greifen, das man mit der Kamera schlecht sieht (verdeckt, durchsichtig, glatt)
- etwas einstecken oder einsetzen, wo man den Kontakt spüren muss

**OFFEN:** Welche Aufgabe genau? Welche Objekte? Wie viele Demonstrationen (grob 50 bis 200 pro Aufgabe ist üblich)?

Was der Roboter am Ende lernt, ist eine **Policy**: eine Funktion
"Kamerabild + Taktilbilder + aktuelle Greiferpose  →  nächste Bewegung + Greifer auf/zu".

## Wie wir vorgehen (Pipeline)

1. **Demonstrieren**: Mit dem Xense UMI die Aufgabe viele Male vormachen. Jede Wiederholung ist eine **Episode**.
2. **Aufbereiten**: Pose berechnen, Kamera und Sensoren zeitlich synchronisieren, schlechte Episoden aussortieren.
3. **Konvertieren** ins **LeRobot-v3-Format** (Hugging Face). Das ist der Teil in diesem Repo (`umi_to_lerobot.py`).
   Pro Zeitschritt speichern wir:
   - `observation.images.camera`: Kamerabild
   - `observation.images.tactile_left/right`: Taktilbilder
   - `observation.state`: Position, Drehung, Greiferöffnung
   - `action`: wohin der Greifer als Nächstes soll
   - `task`: die Aufgabe als Text, z. B. "pick up the cup"
4. **Hochladen** auf Hugging Face, damit das ganze Team und die Trainingsskripte darauf zugreifen können.
5. **Trainieren** mit LeRobot:
   - Klassisches Imitation Learning: **ACT** oder **Diffusion Policy**
   - **VLA** (Vision-Language-Action): großes vortrainiertes Modell wie **SmolVLA** oder **π0.5**, das wir mit unseren Daten nachtrainieren.
     Vorteil: versteht die Aufgabe als Text und braucht oft weniger eigene Daten.
   - **OFFEN:** Welche Policy? Mit oder ohne Taktilbilder als Eingabe (spannender Vergleich für den Bericht)?
6. **Übertragen und testen**: Policy auf dem echten Roboter laufen lassen, Erfolgsrate messen.

## Warum ist das interessant?

- Kameras allein scheitern oft genau im Moment des Greifens: Die Finger verdecken das Objekt, und Kraft sieht man nicht.
- Taktile Sensoren liefern genau diese fehlende Information.
- Mögliche Kernfrage für den Bericht: **Greift die Policy besser, wenn sie auch fühlen kann?**
  (Vergleich: nur Kamera vs. Kamera + Taktil)

## Wer macht was

| Person | Aufgabe |
|---|---|
| wiz | Daten ins LeRobot-v3-Format umwandeln, Hugging-Face-Datensatz |
| **OFFEN** | Datensammlung mit dem Xense UMI |
| **OFFEN** | Training der Policy |
| **OFFEN** | Test auf dem Roboter, Bericht |

## Abgabe

Teambericht (Report 3) mit: Ziele, Workflow, Ergebnisse, Stand, Grenzen, Quellen
und einer Beitragstabelle (Name, Matrikelnummer, Aufgaben, Ergebnisse, Prozent = 100) mit Unterschrift und Datum.

## Quellen
- Chi et al., *Universal Manipulation Interface* (RSS 2024): https://umi-gripper.github.io
- LeRobot Dataset v3: https://huggingface.co/docs/lerobot/lerobot-dataset-v3
- LeRobot: https://github.com/huggingface/lerobot
