# Xense-UMI – MuJoCo Simulation & Tactile Dataset

MuJoCo simulation and interactive 3D replay of the Xense XTac-UMI G1 handheld gripper with synchronized optical tactile images, plus a physics-based grasping experiment comparing tactile vs. vision-only control.

![Whiteboard replay in MuJoCo with synchronized tactile images](sim/media/xtac_whiteboard.png)
*Whiteboard recording in 3D replay: measured Xense grippers with estimated board eraser on the left, synchronized optical tactile images and frame-0 difference maps on the right.*

![MagicCube replay in MuJoCo with synchronized tactile images](sim/media/xtac_magiccube.png)
*Bimanual MagicCube replay with synchronized tactile display for both grippers.*

## Dataset

The whiteboard dataset is hosted on Hugging Face in LeRobot v3 format:
- **[ma2435/xtac-umi-whiteboard](https://huggingface.co/datasets/ma2435/xtac-umi-whiteboard)** (44 episodes at 30 Hz, train `0–33`, validation `34–43`, 8 synchronized video streams including 4 optical tactile sensors)

## Quickstart: Run the Simulation

Tested with Python 3.13 and MuJoCo 4.1 (CPU only).

```powershell
# 1. Create a virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. If the Hugging Face dataset is private, log in once
hf auth login

# 3. Launch the interactive 3D replay with synchronized tactile images
python sim/replay_xtac.py --task board --viewer
```

On Linux/macOS, use `source .venv/bin/activate` instead of `.\.venv\Scripts\Activate.ps1`. On Windows, after setup you can also double-click [sim/Whiteboard.cmd](sim/Whiteboard.cmd).

On first launch, `sim/replay_xtac.py` automatically downloads metadata, trajectories, and tactile videos from `ma2435/xtac-umi-whiteboard` into the local Hugging Face cache. You can also pass a local LeRobot v3 directory, a `.zip` archive, or a Hugging Face repo ID/URL directly:

```powershell
python sim/replay_xtac.py ma2435/xtac-umi-whiteboard --viewer
```

See [sim/README.md](sim/README.md) for viewer controls, video export options, and the separate contact-physics grasping experiment (`sim/experiment.py`, `sim/umi_sim.py`).

## Contents

| Path | Description |
|---|---|
| `sim/` | MuJoCo simulation, 3D replay (`replay_xtac.py`), Xense gripper models (`sim/xtac/`), and grasping experiment ([sim/README.md](sim/README.md)) |
| `requirements.txt` | Python dependencies for the simulation, viewer, and Hugging Face download |

## Loading the Dataset for Training (Optional)

For policy training with LeRobot, additionally install `pip install "lerobot[dataset,training]"`:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = "ma2435/xtac-umi-whiteboard"
train = LeRobotDataset(repo_id, episodes=list(range(34)), video_backend="pyav")
val = LeRobotDataset(repo_id, episodes=list(range(34, 44)), video_backend="pyav")
```
