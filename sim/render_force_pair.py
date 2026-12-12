"""Gleicher Griff, zwei Kraefte: Kamera sieht keinen Unterschied, Taktil schon."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, imageio.v3 as iio
import umi_sim
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
seed = int(sys.argv[2])
umi_sim.TAC_W, umi_sim.TAC_H = 480, 360
_F = umi_sim.Fisheye
class BigFisheye(_F):
    def __init__(self, model, out_wh=(720, 540), src=1080, fovy_deg=umi_sim.WRIST_FOVY):
        super().__init__(model, out_wh, src, fovy_deg)
umi_sim.Fisheye = BigFisheye
for name, sq in [("soft", 0.0015), ("hard", 0.012)]:
    umi_sim.VISION_SQUEEZE = sq
    ep = umi_sim.run_episode(seed, "vision", False, cam_wh=(720, 540))
    f = ep["tactile_force"]; fn = np.maximum(f[:, 0], f[:, 3])
    c = np.nonzero(fn > 0.2)[0]; k = c[0] + 25
    iio.imwrite(out / f"pair_{name}_cam.png", ep["camera"][k])
    iio.imwrite(out / f"pair_{name}_tac.png", ep["tactile_left"][k])
    print(name, k, round(float(fn[k]), 2), "N")
