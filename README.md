# Xense-UMI → LeRobot v3 → Policy

Worum es im Projekt geht: [docs/projekt.md](docs/projekt.md)

Stand: 11.12.2026, getestet mit `lerobot==0.7.1` (Python 3.13, nur CPU).

## Ordner
| Ordner | Inhalt |
|---|---|
| `sim/` | MuJoCo-Simulation des Xense-UMI-Greifers mit Tastsinn, Experiment mit vs. ohne Taktil ([sim/README.md](sim/README.md)) |
| `pitch/` | 15-Minuten-Pitch als PowerPoint und PDF, `build.js` erzeugt die Folien neu |
| `docs/` | [Projektbeschreibung](docs/projektbeschreibung.md), [Projektidee](docs/projekt.md), [ähnliche Projekte](docs/aehnliche_projekte.md) |

## Dateien
| Datei | Wozu |
|---|---|
| `lerobot_v3_lernnotebook.ipynb` | Lern-Notebook in 10 Levels, mit Quiz und Challenges |
| `umi_to_lerobot.py` | Converter: Rohdaten (Ordner oder UMI-Zarr) → LeRobot v3, optional Upload |
| `make_dummy_data.py` | Fake-Episoden (Greifer greift roten Ball, mit Taktilbildern) zum Testen |

Installation: `pip install "lerobot[dataset,training]==0.7.1" zarr matplotlib pandas jupyter` plus ffmpeg.

## Pipeline
1. **Aufnehmen**: Xense UMI zeichnet Kamera-Video, Taktilbilder und Greiferöffnung auf.
2. **Pose bestimmen**: Die Greiferpose kommt beim UMI meist aus SLAM auf dem Kamera-Video (oder aus Tracking). Das muss vor der Konvertierung passiert sein.
3. **Synchronisieren**: Alle Ströme auf die Kamera-Zeitstempel bringen (gleiche Frame-Anzahl pro Episode).
4. **Konvertieren** (`umi_to_lerobot.py`): pro Frame `observation.images.*`, `observation.state` (7D: xyz, Axis-Angle, Greifer), `action` (Zustand von t+1) und `task`-Text.
5. **Prüfen**: im Notebook laden, Bilder und Kurven anschauen, kaputte Episoden aussortieren.
6. **Hochladen**: `push_to_hub()` auf Hugging Face (privat).
7. **Trainieren**: `lerobot-train --policy.type=act|diffusion|smolvla|pi05 ...` auf einer GPU.
8. **Transfer**: Policy auf dem Roboter mit gleichem Greifer und gleicher Kamera ausführen.

## Offene Annahmen (prüfen, sobald die Daten da sind)
- Dateinamen und Keys (`camera.mp4`, `lowdim.npz`, `tactile_left.mp4`, Zarr-Keys)
- FPS (angenommen 30) und ob Taktilsensor und Kamera gleich schnell laufen
- Rotationsformat (Axis-Angle angenommen) und Koordinatensystem
- Absolute oder relative Aktionen (`--relative-action`)
- Echte UMI-Zarrs sind mit JpegXL komprimiert, dann braucht man `imagecodecs`
- Der Loader liest eine Episode komplett in den RAM. Bei langen Episoden in hoher Auflösung vorher verkleinern.

## Hugging Face
1. Account anlegen, am besten eine **Organization** fürs Team.
2. Token mit Write-Rechten erstellen, dann `hf auth login`.
3. `python umi_to_lerobot.py ... --repo-id <org>/xense_umi_<aufgabe> --push --private`
4. Ansehen: https://huggingface.co/spaces/lerobot/visualize_dataset
