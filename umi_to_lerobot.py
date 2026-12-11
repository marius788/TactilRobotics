#!/usr/bin/env python3
"""
Xense-UMI Aufnahmen  ->  LeRobot v3 Dataset
===========================================

Getestet mit lerobot==0.7.1 (Dezember 2026), Python 3.13.

!!! WICHTIG: Die echten Rohdaten liegen noch nicht vor. Alles unten, was mit
!!! "ANNAHME" markiert ist, muss angepasst werden, sobald wir die Daten sehen.

Zwei Eingabeformate werden unterstuetzt:

  A) "folder"  (ANNAHME: so koennte der Xense-Export aussehen)
     raw_dir/
       episode_000/
         camera.mp4          RGB-Video der Greiferkamera (z. B. GoPro / Fisheye)
         tactile_left.mp4    Taktilbild Xense-Sensor links   (optional)
         tactile_right.mp4   Taktilbild Xense-Sensor rechts  (optional)
         lowdim.npz          Arrays mit gleicher Laenge wie die Videos:
                               eef_pos   (T,3)  Position in m
                               eef_rot   (T,3)  Rotation als Axis-Angle in rad
                               gripper   (T,1)  Greiferoeffnung in m
         task.txt            (optional) Aufgabe als Text, z. B. "pick up the cup"
       episode_001/ ...

  B) "zarr"  (Format des originalen UMI-Repos, real-stanford/universal_manipulation_interface)
     dataset.zarr/
       data/camera0_rgb                 (N,H,W,3) uint8
       data/robot0_eef_pos              (N,3)
       data/robot0_eef_rot_axis_angle   (N,3)
       data/robot0_gripper_width        (N,1)
       data/tactile_left / tactile_right (N,H,W,3)  <- ANNAHME, Name unbekannt
       meta/episode_ends                (E,)  Index NACH dem letzten Frame jeder Episode
     Hinweis: Echte UMI-Zarrs sind mit JpegXL komprimiert. Dann vor dem Lesen
     `pip install imagecodecs` und `from imagecodecs.numcodecs import register_codecs; register_codecs()`.

Was im LeRobot-Datensatz landet (pro Frame):
  observation.images.camera         Video  (H,W,3)
  observation.images.tactile_left   Video  (optional)
  observation.images.tactile_right  Video  (optional)
  observation.state   float32 (7,)  [x,y,z, rx,ry,rz, gripper]  = aktueller Zustand
  action              float32 (7,)  dasselbe, aber vom NAECHSTEN Frame
                                    (ANNAHME: absolute Zielpose. Alternativ relative Aktion,
                                     siehe --relative-action)

Aufruf:
  python umi_to_lerobot.py --input raw_dir --format folder \
      --repo-id wiz/xense_umi_test --out ./lerobot_out --fps 30 --task "pick up the cup"
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

# ---------------------------------------------------------------------------
# Datenstruktur fuer eine Episode (unabhaengig vom Eingabeformat)
# ---------------------------------------------------------------------------

STATE_NAMES = ["x", "y", "z", "rx", "ry", "rz", "gripper"]


@dataclass
class Episode:
    camera: np.ndarray                         # (T,H,W,3) uint8
    eef_pos: np.ndarray                        # (T,3)
    eef_rot: np.ndarray                        # (T,3) axis-angle
    gripper: np.ndarray                        # (T,1)
    tactile: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (T,H,W,3)
    task: str | None = None

    def __len__(self) -> int:
        return len(self.camera)

    def check(self) -> None:
        T = len(self)
        for name, arr in [("eef_pos", self.eef_pos), ("eef_rot", self.eef_rot), ("gripper", self.gripper),
                          *self.tactile.items()]:
            if len(arr) != T:
                raise ValueError(f"{name} hat {len(arr)} Frames, Kamera hat {T}. Erst synchronisieren!")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def read_video(path: Path) -> np.ndarray:
    """Liest ein MP4 komplett als (T,H,W,3) uint8 RGB in den Speicher."""
    import av
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    return np.stack(frames)


def load_folder_format(raw_dir: Path) -> Iterator[Episode]:
    for ep_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        low = np.load(ep_dir / "lowdim.npz")                     # ANNAHME: Dateiname + Keys
        tactile = {}
        for side in ("left", "right"):
            f = ep_dir / f"tactile_{side}.mp4"                   # ANNAHME
            if f.exists():
                tactile[f"tactile_{side}"] = read_video(f)
        task_file = ep_dir / "task.txt"
        yield Episode(
            camera=read_video(ep_dir / "camera.mp4"),            # ANNAHME
            eef_pos=low["eef_pos"],
            eef_rot=low["eef_rot"],
            gripper=low["gripper"].reshape(-1, 1),
            tactile=tactile,
            task=task_file.read_text().strip() if task_file.exists() else None,
        )


def load_zarr_format(zarr_path: Path) -> Iterator[Episode]:
    import zarr
    root = zarr.open(str(zarr_path), mode="r")
    data, ends = root["data"], np.asarray(root["meta"]["episode_ends"][:])
    starts = np.concatenate([[0], ends[:-1]])
    tactile_keys = [k for k in ("tactile_left", "tactile_right") if k in data]  # ANNAHME: Namen
    for s, e in zip(starts, ends):
        yield Episode(
            camera=np.asarray(data["camera0_rgb"][s:e]),
            eef_pos=np.asarray(data["robot0_eef_pos"][s:e]),
            eef_rot=np.asarray(data["robot0_eef_rot_axis_angle"][s:e]),
            gripper=np.asarray(data["robot0_gripper_width"][s:e]).reshape(-1, 1),
            tactile={k: np.asarray(data[k][s:e]) for k in tactile_keys},
        )


LOADERS = {"folder": load_folder_format, "zarr": load_zarr_format}


# ---------------------------------------------------------------------------
# Umrechnung Episode -> LeRobot-Frames
# ---------------------------------------------------------------------------

def episode_to_state_action(ep: Episode, relative_action: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """state[t] = Pose+Greifer zum Zeitpunkt t; action[t] = Ziel fuer t+1."""
    state = np.concatenate([ep.eef_pos, ep.eef_rot, ep.gripper], axis=1).astype(np.float32)
    nxt = np.concatenate([state[1:], state[-1:]], axis=0)        # letzter Frame: "stehen bleiben"
    action = nxt - state if relative_action else nxt
    if relative_action:
        action[:, 6] = nxt[:, 6]                                 # Greifer bleibt absolut
    # Hinweis: Rotations-Differenz per Subtraktion von Axis-Angle ist nur fuer kleine
    # Bewegungen ok. Sauber waere scipy.spatial.transform.Rotation.
    return state, action.astype(np.float32)


def build_features(first: Episode) -> dict:
    h, w, _ = first.camera.shape[1:]
    feats = {
        "observation.images.camera": {"dtype": "video", "shape": (h, w, 3),
                                      "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
    }
    for name, arr in first.tactile.items():
        th, tw, _ = arr.shape[1:]
        feats[f"observation.images.{name}"] = {"dtype": "video", "shape": (th, tw, 3),
                                               "names": ["height", "width", "channels"]}
    return feats


def convert(input_path: Path, fmt: str, repo_id: str, out_dir: Path, fps: int,
            default_task: str, relative_action: bool = False, overwrite: bool = False,
            max_episodes: int | None = None):
    from lerobot.datasets import LeRobotDataset

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} existiert schon (benutze --overwrite)")
        shutil.rmtree(out_dir)

    episodes = LOADERS[fmt](input_path)
    dataset = None
    for i, ep in enumerate(episodes):
        if max_episodes is not None and i >= max_episodes:
            break
        ep.check()
        if dataset is None:
            dataset = LeRobotDataset.create(
                repo_id=repo_id, fps=fps, root=out_dir,
                features=build_features(ep), robot_type="xense_umi", use_videos=True,
            )
        state, action = episode_to_state_action(ep, relative_action)
        task = ep.task or default_task
        for t in range(len(ep)):
            frame = {
                "observation.images.camera": ep.camera[t],
                "observation.state": state[t],
                "action": action[t],
                "task": task,
            }
            for name, arr in ep.tactile.items():
                frame[f"observation.images.{name}"] = arr[t]
            dataset.add_frame(frame)
        dataset.save_episode()
        print(f"Episode {i}: {len(ep)} Frames gespeichert ({task!r})")

    if dataset is None:
        raise RuntimeError("Keine Episoden gefunden.")
    dataset.finalize()          # Pflicht! Sonst sind die Parquet-Dateien unvollstaendig.
    print(f"Fertig: {dataset.meta.total_episodes} Episoden, {dataset.meta.total_frames} Frames -> {out_dir}")
    return dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--format", choices=list(LOADERS), default="folder")
    ap.add_argument("--repo-id", required=True, help="z. B. <hf_user>/xense_umi_cup")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=30, help="ANNAHME: 30 Hz, an Kamera anpassen")
    ap.add_argument("--task", default="pick up the object")
    ap.add_argument("--relative-action", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-episodes", type=int)
    ap.add_argument("--push", action="store_true", help="Nach Hugging Face hochladen (vorher `hf auth login`)")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    ds = convert(a.input, a.format, a.repo_id, a.out, a.fps, a.task, a.relative_action, a.overwrite, a.max_episodes)
    if a.push:
        ds.push_to_hub(private=a.private, tags=["xense", "umi", "tactile"])


if __name__ == "__main__":
    main()
