import sys, numpy as np, mujoco, imageio.v3 as iio, umi_sim
seed = int(sys.argv[1]); out = sys.argv[2]
m0 = umi_sim.run_episode(seed, "tactile", False, render=False)["meta"]["object"]
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [m0["x"] - 0.07, m0["y"], 0.09]   # Blickpunkt links vom Objekt -> Objekt rechts im Bild
cam.distance = 0.42; cam.azimuth = 120; cam.elevation = -12
ep = umi_sim.run_episode(seed, "tactile", False, render_scene=True, scene_cam=cam, scene_wh=(1920, 1080), render=False)
n = len(ep["scene"])
for k in range(0, n, 6):
    iio.imwrite(f"{out}/hero_{seed}_{k:03d}.png", ep["scene"][k])
iio.imwrite(f"{out}/hero_{seed}.mp4", ep["scene"], fps=30, codec="libx264")
print(n)
