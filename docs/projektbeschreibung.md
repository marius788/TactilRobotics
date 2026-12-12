# Projektbeschreibung: Greifen mit Gefühl

Stand: 11.12.2026 · Online-Fassung: https://claude.ai/artifact/JAeqgYQM54foydZMBMiWx2

## Kurzfassung

Wir bringen einem Roboter das Greifen bei, indem ein Mensch die Bewegung mit einem Handgreifer vormacht, der nicht nur sieht, sondern auch fühlt. Der Greifer ist eine **Xense UMI** mit Handgelenk-Kamera und zwei visuotaktilen Fingern. Aus den Aufnahmen bauen wir einen Datensatz im **LeRobot-v3-Format** und trainieren darauf eine Policy (ACT oder ein Vision-Language-Action-Modell wie SmolVLA).

**Kernfrage:** Greift eine gelernte Policy zuverlässiger, wenn sie neben dem Kamerabild auch die Taktilbilder bekommt?

Eine MuJoCo-Simulation des Greifers zeigt schon jetzt, warum sich die Frage lohnt: Mit Tastsinn gelingen 87 % der Griffe an zerbrechlichen Objekten, ohne Tastsinn je nach Einstellung nur 48 bis 81 %.

## Problem: Im Moment des Greifens wird die Kamera blind

Roboter, die per Imitation Learning greifen, verlassen sich fast nur auf Kameras. Genau beim Greifen reicht das nicht:

- **Verdeckung:** Die Finger schieben sich vor das Objekt. Die Handgelenk-Kamera sieht dann vor allem Finger.
- **Kraft ist unsichtbar:** Ob ein Objekt fest genug sitzt oder gleich zerdrückt wird, sieht man im Bild nicht. Eine Himbeere und ein roter Gummiball sehen gleich aus und brauchen völlig andere Griffe.
- **Rutschen sieht man zu spät:** Wenn ein Objekt im Bild sichtbar rutscht, ist es meist schon zu spät.

Verwandte Arbeiten zeigen, dass Tastsinn hier viel bringt: FreeTacMan meldet 71 % Erfolg mit Taktil gegenüber 21 % ohne, ViTaMIn 0,7 gegenüber 0,1 bei kontaktreichen Aufgaben (Quellen unten).

## Ansatz: Vormachen, aufzeichnen, lernen

Wir folgen der Idee des Universal Manipulation Interface (UMI, Chi et al. 2024): Statt einen Roboter fernzusteuern, macht ein Mensch die Aufgabe mit einem Handgreifer vor. Das geht schnell und überall.

**Der Greifer (Annahme: Xense XTAC UMI G1, am Gerät prüfen)**

| Datenstrom | Laut Hersteller |
| --- | --- |
| Handgelenk-Kamera | Fisheye 190°, bis 1920×1080 bei 60 FPS |
| 2 Taktilsensoren (Gel + Kamera) | bis 640×480 bei 120 FPS, 0–25 N |
| Taktil-Ausgaben | Rohbild, Tiefe, Kraftverteilung, 6D-Gesamtkraft |
| IMU | 9-Achsen, 200 Hz |
| Greiferöffnung | 0–150 mm |
| Export | laut Hersteller LeRobot und MCAP (noch nicht geprüft) |

**Pipeline**

1. **Demonstrieren:** die Aufgabe 50 bis 200 Mal mit der Xense UMI vormachen. Jede Wiederholung ist eine Episode.
2. **Aufbereiten:** Greiferpose bestimmen (SLAM oder Tracking), Kamera, Taktil und Greifer auf eine Zeitachse bringen, schlechte Episoden aussortieren.
3. **Konvertieren ins LeRobot-v3-Format** (Hugging Face): pro Zeitschritt Kamerabild, zwei Taktilbilder, Zustand (Position, Drehung, Greiferöffnung), Aktion und Aufgabentext. Der Konverter `umi_to_lerobot.py` steht und ist mit lerobot 0.7.1 getestet.
4. **Trainieren:** ACT oder Diffusion Policy als klassisches Imitation Learning, SmolVLA oder π0.5 als vortrainiertes Vision-Language-Action-Modell.
5. **Vergleichen:** dieselbe Policy einmal nur mit Kamera, einmal mit Kamera und Taktil.
6. **Übertragen:** die Policy auf dem Roboter ausführen und die Erfolgsrate messen. Wahrscheinliche Zielplattform ist der DOBOT X-Trainer.

## MuJoCo-Simulation: erstes Ergebnis vor den echten Daten

Solange die echten Aufnahmen fehlen, testen wir die ganze Kette in einer MuJoCo-Simulation (MuJoCo 4.1). Sie bildet den Handgreifer möglichst nah an der Xense UMI nach:

- **Greifer:** frei geführter Parallelgreifer mit Pistolengriff, 0–120 mm Öffnung, kraftbegrenzter Fingerantrieb (40 N).
- **Handgelenk-Kamera:** Weitwinkel mit Fisheye-Verzerrung (120° statt 190°, weil MuJoCo nur Lochkamera rendert).
- **Taktilsensoren:** Pro Finger ein weiches Gel-Pad. Eine Tiefenkamera im Finger misst den Abdruck, daraus entsteht ein GelSight-artiges Bild mit Markern, die sich mit der Scherkraft verschieben (Prinzip wie TACTO). Dazu echte Normal- und Scherkräfte aus der Physik.
- **Hand:** Zittern (8–12 Hz) und langsames Driften wie bei einer echten Hand, Bahnen und Tempo variieren.
- **Objekte:** Quader, Zylinder, Kugeln mit zufälliger Größe, Masse (50–350 g), Reibung (0,35–1,0) und Bruchgrenze (6–12 N).

Die Simulation schreibt Episoden im selben Ordnerformat, das unser Konverter liest. 30 Demonstrationen sind erzeugt und ins LeRobot-v3-Format gebracht.

**Experiment:** Zwei skriptierte Greifstrategien an zerbrechlichen Objekten. „Nur Kamera“ schließt auf die geschätzte Objektbreite plus eine fest eingestellte Vorspannung. „Mit Tastsinn“ regelt die Kontaktkraft und greift nach, wenn das Objekt zu rutschen beginnt.

![Greiferfolg mit und ohne Tastsinn](img/sim_ergebnis.png)

Ohne Tastsinn gibt es keinen Wert, der für alle Objekte passt: Wenig Vorspannung lässt schwere Objekte fallen, viel Vorspannung zerdrückt weiche. Mit Tastsinn passt sich die Kraft jedem Objekt an, ohne Einstellen.

**Grenzen:** Das Gel ist kein echter weicher Körper, die Taktilbilder sind eine Näherung, und beide Strategien sind von Hand geschrieben. Die Zahlen zeigen, dass die Information im Tastsinn steckt. Ob eine gelernte Policy sie nutzt, muss das echte Experiment zeigen.

## Stand und offene Punkte

Die Datenkette steht, es fehlen die echten Aufnahmen und der Roboter.

| Baustein | Stand |
| --- | --- |
| Konverter Rohdaten → LeRobot v3 | fertig, getestet mit lerobot 0.7.1 |
| Lern-Notebook zu LeRobot v3 (Deutsch) | fertig |
| MuJoCo-Simulation mit Taktil | fertig, 30 Demo-Episoden erzeugt |
| Experiment mit vs. ohne Tastsinn (Simulation) | fertig, 1.400 Versuche |
| Echte Aufnahmen mit der Xense UMI | offen |
| Policy-Training auf echten Daten | offen |
| Test auf dem Roboter | offen |

**Offene Entscheidungen**

- [ ] Welche Aufgabe und welche Objekte? Vorschlag: ein weiches oder zerbrechliches Objekt greifen und anheben.
- [ ] Exportiert Xense-Studio schon LeRobot? Wenn ja, wird der Konverter zum Nachbearbeiter.
- [ ] Woher kommt die Greiferpose (SLAM aus dem Kamerabild oder externer Tracker)?
- [ ] Welche Policy zuerst: ACT als schnelle Basis, danach SmolVLA?
- [ ] Zielroboter bestätigen (DOBOT X-Trainer?) und wie er angesteuert wird.

**Größte Risiken**

- **Embodiment Gap:** Die Finger der UMI und des X-Trainers haben eine andere Form. Eine Policy, die mit den UMI-Fingern gelernt hat, sieht und fühlt auf dem Roboter etwas anderes. Gegenmittel: dieselben Finger und Sensoren auf den Roboter montieren oder auf beiden Seiten nur relative Bewegungen und Kraft nutzen.
- **Datenmenge:** Üblich sind 50 bis 200 Demonstrationen pro Aufgabe. Dafür braucht es feste Aufnahmetermine.
- **Sim-to-Real:** Die Simulation zeigt die Idee, nicht die echten Zahlen. Die echten Taktilbilder sehen anders aus.

## Team und Quellen

| Person | Aufgabe |
| --- | --- |
| wiz | Datenkonvertierung ins LeRobot-v3-Format, Hugging-Face-Datensatz, Simulation |
| offen | Datensammlung mit der Xense UMI |
| offen | Policy-Training |
| offen | Test auf dem Roboter, Bericht |

**Quellen**

- Chi et al., [Universal Manipulation Interface](https://umi-gripper.github.io) (RSS 2024)
- [Xense XTAC UMI G1](https://www.xenserobotics.com/product/392226/detail/22), Produktseite
- [FreeTacMan](https://opendrivelab.com/FreeTacMan) (2025), 71 % vs. 21 % mit und ohne Taktil
- [ViTaMIn](https://chuanyune.github.io/ViTaMIn_page) (2025), visuotaktiler Handgreifer
- [LeFlexiTac](https://tna001-ai.github.io/tactile-lerobot-website/) (2026), Taktil direkt in LeRobot
- Wang et al., [TACTO](https://github.com/facebookresearch/tacto) (RA-L 2022), Taktil-Simulation aus Tiefenbildern
- [LeRobot Dataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), Hugging Face
- [MuJoCo](https://mujoco.org), Physik-Simulator
