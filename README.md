# Xense-UMI – MuJoCo-Simulation & Taktil-Datensatz

MuJoCo-Simulation und interaktives 3D-Replay des Xense-XTac-UMI-G1-Handgreifers mit synchronen Taktilbildern sowie Greifexperiment mit vs. ohne Tastsinn.

![Whiteboard-Replay in MuJoCo mit synchronen Taktilbildern](sim/media/xtac_whiteboard.png)
*Whiteboard-Aufnahme im 3D-Replay: links die gemessenen Xense-Greifer mit geschätztem Tafelwischer, rechts die vier echten optischen Taktilbilder und ihre Differenz zu Bild 0.*

![MagicCube-Replay in MuJoCo mit synchronen Taktilbildern](sim/media/xtac_magiccube.png)
*Zweihändiges MagicCube-Replay mit synchroner Taktilanzeige beider Greifer.*

## Datensatz

Der Whiteboard-Datensatz liegt im LeRobot-v3-Format auf Hugging Face:
- **[ma2435/xtac-umi-whiteboard](https://huggingface.co/datasets/ma2435/xtac-umi-whiteboard)** (44 Episoden bei 30 Hz, Train `0–33`, Validation `34–43`, 8 synchrone Kameraströme inkl. 4 optischer Taktilsensoren)

## Schnellstart: Simulation abspielen

Getestet mit Python 3.13 und MuJoCo 4.1 (nur CPU).

```powershell
# 1. Umgebung anlegen und Abhängigkeiten installieren
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Falls der Hugging-Face-Datensatz privat ist: einmalig anmelden
hf auth login

# 3. Interaktive 3D-Simulation mit echten Taktilbildern starten
python sim/replay_xtac.py --task board --viewer
```

Unter Linux/macOS statt `.\.venv\Scripts\Activate.ps1` einfach `source .venv/bin/activate` verwenden. Unter Windows genügt nach der Installation auch ein Doppelklick auf [sim/Whiteboard.cmd](sim/Whiteboard.cmd).

Beim ersten Start lädt `sim/replay_xtac.py` automatisch Metadaten, Posen und Taktilvideos aus `ma2435/xtac-umi-whiteboard` in den lokalen Hugging-Face-Cache. Alternativ kann ein lokaler LeRobot-v3-Ordner, eine `.zip`-Datei oder direkt eine Repo-ID/URL übergeben werden:

```powershell
python sim/replay_xtac.py ma2435/xtac-umi-whiteboard --viewer
```

Alle Steuerungen, Video-Exporte und das separate Greifexperiment mit Kontaktphysik (`sim/experiment.py`, `sim/umi_sim.py`) sind in [sim/README.md](sim/README.md) beschrieben.

## Inhalt

| Pfad | Inhalt |
|---|---|
| `sim/` | MuJoCo-Simulation, 3D-Replay (`replay_xtac.py`), Xense-Greifermodelle (`sim/xtac/`) und Greifexperiment ([sim/README.md](sim/README.md)) |
| `requirements.txt` | Python-Abhängigkeiten für Simulation, Viewer und Hugging-Face-Download |

## Datensatz für Training laden (optional)

Für Policy-Training mit LeRobot zusätzlich `pip install "lerobot[dataset,training]"` installieren:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "ma2435/xtac-umi-whiteboard"
train = LeRobotDataset(repo_id, episodes=list(range(34)), video_backend="pyav")
val = LeRobotDataset(repo_id, episodes=list(range(34, 44)), video_backend="pyav")
```
