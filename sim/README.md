# MuJoCo-Simulation: Xense-UMI-Greifer mit Tastsinn

Stand: 11.12.2026, MuJoCo 4.1, lerobot 0.7.1, Python 3.13, nur CPU.

Die beiden Replays zeigen Aufnahmen mit den originalen Xense-Handgreifern. Das separate Greifexperiment in `umi_sim.py` erzeugt synthetische Trainingsdaten mit einem vereinfachten, dynamischen Modell.

## Echte Aufnahmen in MuJoCo abspielen

Die benötigten Pakete werden einmalig aus dem Projektverzeichnis installiert:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Falls der Whiteboard-Datensatz [ma2435/xtac-umi-whiteboard](https://huggingface.co/datasets/ma2435/xtac-umi-whiteboard) auf Hugging Face privat ist, vorher einmalig `hf auth login` ausführen.

Unter Windows mit eingerichteter Projektumgebung genügt danach ein Doppelklick auf [Whiteboard.cmd](Whiteboard.cmd) (oder [MagicCube.cmd](MagicCube.cmd), falls ein lokales MagicCube-Archiv unter `Data/` liegt).

Im linken Feld läuft die 3D-Szene. Rechts zeigt jedes Greiferpaar oben die beiden echten Taktilbilder aus dem LeRobot-v3-Datensatz. Die hellen Stellen darunter zeigen, wo sich das Bild gegenüber dem ersten Bild der Episode verändert hat. Die Helligkeit ist keine Kraftmessung. Die Zuordnung links und rechts folgt den Sensornamen im Export.

| Steuerung | Funktion |
|---|---|
| P oder Leertaste | Pause und Wiedergabe beider Felder |
| Pfeile links und rechts | Pausieren und ein Bild zurück oder vor |
| Klick auf die Zeitleiste | Pausieren und das ausgewählte Bild anzeigen |
| N und B | Nächste und vorherige Episode |
| Linke oder rechte Maustaste ziehen, Mausrad | Drehen, Verschieben, Zoomen |
| R und Esc | Kamera zurücksetzen bzw. Viewer schließen |

Die folgenden Befehle laufen aus dem **Projektverzeichnis** (mit aktivierter Umgebung):

```powershell
# Interaktive 3D-Wiedergabe: Whiteboard (lädt ma2435/xtac-umi-whiteboard von Hugging Face, falls nichts unter Data/ liegt)
python sim/replay_xtac.py --task board --viewer
python sim/replay_xtac.py ma2435/xtac-umi-whiteboard --viewer

# Interaktive 3D-Wiedergabe: MagicCube (benötigt lokales Archiv unter Data/ oder Pfadangabe)
python sim/replay_xtac.py --task magiccube --viewer

# Viewer als Video oder einzelnes Bild speichern
python sim/replay_xtac.py --task board --episode 8 --frame 155 --capture outputs/mujoco/XTac_Whiteboard.png
python sim/replay_xtac.py --task magiccube --episode 8 --capture outputs/mujoco/XTac_MagicCube.mp4

# Optionaler Vergleich mit Kopfkamera und vier kleinen Taktilbildern
python sim/replay_xtac.py --task board --episode 8 --video outputs/mujoco/Whiteboard_08.mp4
python sim/replay_xtac.py --task magiccube --episode 8 --video outputs/mujoco/MagicCube_08.mp4

# Tests ohne Aufnahmedaten
python -m unittest sim.test_replay_xtac
```

Das Skript sucht zunächst unter `Data/` nach einem lokalen LeRobot-v3-ZIP (`*{task}*lerobot*.zip`) oder -Ordner. Für `--task board` lädt es ansonsten automatisch [ma2435/xtac-umi-whiteboard](https://huggingface.co/datasets/ma2435/xtac-umi-whiteboard) in den lokalen Hugging-Face-Cache (nur Metadaten, Posen und benötigte Videos). Als erstes Argument ist auch ein direkter ZIP-Pfad, lokaler Ordner oder eine Hugging-Face-Repo-ID/URL möglich. Ohne `--episode` laufen alle Episoden in Reihenfolge ab. Ohne Ausgabeoption prüft das Skript alle Posen in MuJoCo. Mit `--check-tactile` werden zusätzlich alle Sensorbilder dekodiert und je Episode Pause und Rücksprung geprüft.

### Was gemessen und was geschätzt ist

- Die Originale stammen aus [Xense Robotics, XTac-UMI G1](https://github.com/XenseRobotics-AI/xtac-umi-description/tree/832d5f2bf6f20f25f95b9350f4e49e1b99b9639f/ros/taccap_master_description). [Lokale Modelldateien und Lizenzen](xtac/HERKUNFT.md) sind enthalten. ROS und ein Netzwerkzugriff sind zum Start entbehrlich.
- `xtac_model.py` platziert alle acht Modellkörper pro Hand anhand des aufgezeichneten Werkzeugmittelpunkts (TCP). Die erste Achse von `mirrored-v1` zeigt zur Spitze und wird zur lokalen +Z-Achse des Herstellermodells. Die linke Öffnungsachse wird gespiegelt. Das Modell verwendet die hinterlegte TCP-Lage bei geschlossenen Fingern. Die normierte Öffnung steuert die Finger gegenläufig von 0 bis zum Modellgrenzwinkel von rund 0,505 rad. Die frühere Schätzung über `--max-gap-mm` entfällt.
- `replay_video.py` nutzt die Dateinummer und den Zeitbereich jeder Episode für alle vier Kameras. Für Bild k werden die Pose und die Videos vom selben 30-Hz-Zeitschritt angezeigt. Beim Springen liest der Decoder ab dem vorigen Schlüsselbild bis zum Zielzeitstempel. Bei langsamer Darstellung kann der Viewer Bilder überspringen. Mit den Pfeiltasten und beim Videoexport ist jedes Bild einzeln verfügbar. Hardwarelatenzen sind aus den Exportzeitstempeln allein nicht bestimmbar.
- **MagicCube** zeigt einen beispielhaft gefärbten 2×2×2-Würfel mit 52 mm Kantenlänge. Die rechte Hand trägt ihn. Wenn beide Hände greifen, folgt der Mittelpunkt beiden Greifern. Die relative Drehung der linken Finger um die Greifrichtung dreht die linke Hälfte. Nach dem Loslassen rastet sie in Vierteldrehungen ein. Die Farbreihenfolge und der tatsächliche Lösungszustand sind unbekannt.
- **Whiteboard** zeigt eine Tafel mit Ablage, Wischer und dem Schriftzug „Tactile“. Aus der oberen Wischbahn wird eine senkrechte Ebene je Episode geschätzt. Der Wischer folgt der rechten Hand. Die Schrift verschwindet abschnittsweise, wenn die modellierte Filzfläche die Mitte eines Strichs an der Tafel überstreicht. Beim Neustart erscheint die Schrift wieder. Sichtbare Reste im Modell erlauben keine Aussage zur tatsächlichen Sauberkeit der Tafel.
- Die Archive enthalten keine Objektposen. `replay_objects.py` schätzt die Griffzeiten anhand der vorhandenen `outputs/taktil/kontakte.csv` bzw. `outputs/board/kontakte.csv` sowie der Greiferhöhe und Öffnung. Ohne Tabellen dienen die Greiferbahnen allein als Anhaltspunkt. Kollisionen sind im Replay deaktiviert und es werden keine Kontaktkräfte berechnet. Für Greifexperimente mit Physik gibt es weiterhin `umi_sim.py`.

## Separates Greifexperiment mit Kontaktphysik

| Teil | Wie simuliert | Echtes Gerät (laut Hersteller) |
|---|---|---|
| Greifer | frei geführt (Hand), 0–120 mm, 40 N Antrieb | 0–150 mm |
| Handgelenk-Kamera | Weitwinkel mit Fisheye-Verzerrung, 120° | Fisheye 190°, 1080p @ 60 FPS |
| Taktilsensoren | Tiefenkamera im Gel-Pad → Abdruck, Schattierung, Marker mit Scherung (Prinzip TACTO) | Gel + Kamera, 640×480 @ 120 FPS |
| Kräfte | Normal- und Scherkraft pro Pad aus der Physik | 6D-Kraft, 0–25 N |
| Hand | Zittern 8–12 Hz, Driften, gebogene Bahnen | Mensch |
| Objekte | Quader, Zylinder, Kugel; 50–350 g; Reibung 0,35–1,0; optional Bruchgrenze 6–12 N | beliebig |

## Dateien

| Datei | Wozu |
|---|---|
| `umi_sim.py` | Simulation und Episoden-Export (folder-Format) |
| `make_dataset.py` | N erfolgreiche Demos parallel erzeugen |
| `experiment.py` | Vergleich mit vs. ohne Tastsinn (ohne Rendering, schnell) |
| `results_experiment.json` | Ergebnis: 1.400 Versuche |
| `render_hero.py`, `render_slides.py`, `render_force_pair.py` | Bilder und Video für Folien |
| (nicht im Repo) | Synthetische Roh-Episoden werden bei Bedarf mit `make_dataset.py` neu erzeugt |
| `media/` | Demo-Video, Kamera- und Taktilbilder |

## Benutzen

```bash
pip install -r ../requirements.txt
# Linux ohne Bildschirm: Offscreen-Rendering über EGL
export MUJOCO_GL=egl

python make_dataset.py --out sim_raw --episodes 30 --workers 4
python experiment.py --n 200 --seed 9000 --out results.json
```

## Ergebnis des Experiments

Zerbrechliche Objekte, je 200 Versuche, neue Zufallsobjekte (Seeds 9000–9199, die Regler wurden auf anderen Seeds eingestellt):

| Strategie | Erfolg | fallen gelassen | zerdrückt |
|---|---|---|---|
| Mit Tastsinn (Kraftregelung + Nachgreifen) | 86,5 % | 12,5 % | 1,0 % |
| Nur Kamera, 1 mm Vorspannung | 47,5 % | 52,0 % | 1,0 % |
| Nur Kamera, 2 mm | 58,5 % | 40,5 % | 1,5 % |
| Nur Kamera, 4 mm | 73,0 % | 23,5 % | 4,0 % |
| Nur Kamera, 6 mm | 80,5 % | 12,0 % | 7,5 % |
| Nur Kamera, 8 mm | 75,0 % | 5,0 % | 20,0 % |
| Nur Kamera, 10 mm | 60,0 % | 1,5 % | 38,5 % |

Lesart: Ohne Tastsinn gibt es keinen festen Wert, der für alle Objekte passt. Mit Tastsinn passt sich die Kraft an, ohne Einstellen.

## Grenzen

- Das Gel ist kein weicher Körper (keine FEM). Die Taktilbilder sind eine Näherung und sehen anders aus als echte Xense-Bilder.
- MuJoCo-Kontakte sind weich und „kriechen“ unter Last. Rutschen zählt deshalb erst ab 3 mm pro Frame.
- MuJoCo nimmt bei zwei Reibwerten das Maximum. Das Pad hat µ = 0,3, damit das Objekt bestimmt.
- Fisheye nur 120° (MuJoCo rendert Lochkamera).
- Beide Greifstrategien sind von Hand geschrieben. Das Experiment zeigt, dass die Information im Tastsinn steckt, nicht, dass eine gelernte Policy sie nutzt.
