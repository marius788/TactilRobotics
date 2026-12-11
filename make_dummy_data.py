#!/usr/bin/env python3
"""
Erzeugt kuenstliche (synthetische) Xense-UMI-Episoden zum Testen des Converters.

Szene: Ein Greifer faehrt auf einen roten Ball zu, schliesst, hebt ihn an.
Taktilbild: wird "heller" mit Kontaktfleck, sobald der Greifer zu ist.

  python make_dummy_data.py --out dummy_raw --format folder --episodes 3
  python make_dummy_data.py --out dummy.zarr --format zarr  --episodes 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def make_episode(T: int = 60, H: int = 96, W: int = 128, TH: int = 64, TW: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T)
    # --- Trajektorie: anfahren (0-0.4), greifen (0.4-0.5), anheben (0.5-1)
    target = np.array([0.4, 0.0, 0.05]) + rng.normal(0, 0.03, 3) * [1, 1, 0]
    start = np.array([0.2, -0.1, 0.25])
    approach = np.clip(t / 0.4, 0, 1)[:, None]
    lift = np.clip((t - 0.5) / 0.5, 0, 1)[:, None]
    pos = start + (target - start) * approach + np.array([0, 0, 0.15]) * lift
    rot = np.tile([np.pi, 0.0, 0.0], (T, 1)) + rng.normal(0, 0.01, (T, 3))
    gripper = np.where(t < 0.45, 0.08, 0.03)[:, None]          # 8 cm offen, 3 cm zu (Ball)

    # --- Kamera: Ball wird groesser beim Anfahren
    yy, xx = np.mgrid[0:H, 0:W]
    cam = np.zeros((T, H, W, 3), np.uint8)
    cam[...] = (40, 60, 40)
    for i in range(T):
        r = 8 + 25 * approach[i, 0]
        cy = H / 2 + 10 * lift[i, 0]
        mask = (yy - cy) ** 2 + (xx - W / 2) ** 2 < r ** 2
        cam[i][mask] = (200, 30, 30)

    # --- Taktil: Kontaktfleck, wenn Greifer zu
    ty, tx = np.mgrid[0:TH, 0:TW]
    blob = np.exp(-(((ty - TH / 2) ** 2 + (tx - TW / 2) ** 2) / (2 * 10 ** 2)))
    tac = {}
    for side in ("left", "right"):
        frames = np.zeros((T, TH, TW, 3), np.uint8)
        for i in range(T):
            pressure = 1.0 if gripper[i, 0] < 0.05 else 0.0
            img = 80 + 150 * pressure * blob + rng.normal(0, 3, (TH, TW))
            frames[i] = np.clip(img, 0, 255)[..., None].astype(np.uint8) * np.array([1, 1, 1], np.uint8)
        tac[f"tactile_{side}"] = frames
    return dict(camera=cam, eef_pos=pos, eef_rot=rot, gripper=gripper, **tac)


def write_mp4(path: Path, frames: np.ndarray, fps: int):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.height, s.width = frames.shape[1:3]
        s.pix_fmt = "yuv420p"
        for f in frames:
            for pkt in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=["folder", "zarr"], default="folder")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    eps = [make_episode(T=50 + 10 * i, seed=i) for i in range(a.episodes)]

    if a.format == "folder":
        for i, ep in enumerate(eps):
            d = a.out / f"episode_{i:03d}"
            d.mkdir(parents=True, exist_ok=True)
            write_mp4(d / "camera.mp4", ep["camera"], a.fps)
            write_mp4(d / "tactile_left.mp4", ep["tactile_left"], a.fps)
            write_mp4(d / "tactile_right.mp4", ep["tactile_right"], a.fps)
            np.savez(d / "lowdim.npz", eef_pos=ep["eef_pos"], eef_rot=ep["eef_rot"], gripper=ep["gripper"])
            (d / "task.txt").write_text("pick up the red ball")
    else:
        import zarr
        root = zarr.open_group(str(a.out), mode="w")
        cat = lambda k: np.concatenate([e[k] for e in eps])
        g = root.create_group("data")
        for src, dst in [("camera", "camera0_rgb"), ("eef_pos", "robot0_eef_pos"),
                         ("eef_rot", "robot0_eef_rot_axis_angle"), ("gripper", "robot0_gripper_width"),
                         ("tactile_left", "tactile_left"), ("tactile_right", "tactile_right")]:
            arr = cat(src)
            g.create_array(dst, data=arr) if hasattr(g, "create_array") else g.array(dst, arr)
        ends = np.cumsum([len(e["camera"]) for e in eps])
        m = root.create_group("meta")
        m.create_array("episode_ends", data=ends) if hasattr(m, "create_array") else m.array("episode_ends", ends)
    print(f"{a.episodes} Dummy-Episoden ({a.format}) -> {a.out}")


if __name__ == "__main__":
    main()
