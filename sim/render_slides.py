"""Hochaufgeloeste Einzelbilder fuer die Folien: Fisheye-Kamera und Taktilbilder."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, imageio.v3 as iio
import umi_sim
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
umi_sim.TAC_W, umi_sim.TAC_H = 480, 360
_F = umi_sim.Fisheye
class BigFisheye(_F):
    def __init__(self, model, out_wh=(720, 540), src=1080, fovy_deg=umi_sim.WRIST_FOVY):
        super().__init__(model, out_wh, src, fovy_deg)
umi_sim.Fisheye = BigFisheye
umi_sim.run_episode.__defaults__  # noqa
for seed in [int(s) for s in sys.argv[2:]]:
    ep = umi_sim.run_episode(seed, "tactile", False, cam_wh=(720, 540))
    f = ep["tactile_force"]; fn = np.maximum(f[:, 0], f[:, 3]); c = np.nonzero(fn > 0.2)[0]
    t = ep["meta"]["object"]["type"]
    picks = {"pre": max(c[0] - 25, 0), "touch": c[0] + 10, "lift": len(fn) - 25, "end": len(fn) - 1}
    for name, k in picks.items():
        iio.imwrite(out / f"{t}_{seed}_cam_{name}.png", ep["camera"][k])
        iio.imwrite(out / f"{t}_{seed}_tacL_{name}.png", ep["tactile_left"][k])
        iio.imwrite(out / f"{t}_{seed}_tacR_{name}.png", ep["tactile_right"][k])
    np.save(out / f"{t}_{seed}_force.npy", f)
    print(seed, t, picks, ep["meta"]["success"])
