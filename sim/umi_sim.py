#!/usr/bin/env python3
"""
MuJoCo-Simulation eines UMI-artigen Handgreifers mit zwei visuotaktilen Fingern (Xense-UMI-Nachbau).

Was simuliert wird
  - Frei gefuehrter Parallelgreifer (wie der Xense UMI in der Hand) ueber einen Mocap-Koerper,
    0-120 mm Oeffnung, kraftbegrenzter Fingerantrieb (40 N), Griff, Abzug, Kameragehaeuse.
  - Handgelenk-Kamera mit Fisheye-Verzerrung (equidistant, 120 Grad statt 190 Grad beim echten Geraet).
  - Zwei Gel-Pads. Pro Pad rendert eine orthografische Tiefenkamera den Abdruck des Objekts; daraus
    entsteht ein GelSight-aehnliches Taktilbild (Schattierung, Oberflaechenstruktur, Marker, die sich
    mit der Scherkraft verschieben). Prinzip wie TACTO (Wang et al. 2022). Dazu die Kontaktkraefte
    (Normal + Scherung) direkt aus der Physik.
  - Menschliche Hand: Tremor 8-12 Hz und langsames Driften, gebogene Bahnen, variable Dauer.
  - Zufaellige Objekte (Quader, Zylinder, Kugel): Groesse, Masse 50-350 g, Reibung 0,35-1,0, Lage, Drehung,
    optional Bruchgrenze 6-12 N ("zerbrechlich").
  - Experten-Skript greift und hebt. Zwei Strategien:
      tactile : schnell anfahren, dann Normalkraft auf 2,5 N regeln; bei Teilschlupf
                (Scherung/Normal > 70 % der Haftreibung) oder Rutschen nachgreifen
      vision  : auf die aus dem Bild geschaetzte Breite (+-3 mm) minus fester Vorspannung schliessen

Grenzen (ehrlich)
  - Das Gel ist kein weicher Koerper (keine FEM), die Taktilbilder sind eine Naeherung aus Tiefe + Kraft.
  - MuJoCo-Kontakte sind weich und erlauben langsames "Kriechen" unter Last. Darum gilt erst schnelle
    Relativbewegung (> 3 mm/Frame) als Rutschen.
  - MuJoCo kombiniert Reibwerte mit dem Maximum; das Pad hat daher mu=0,3, damit das Objekt bestimmt.
  - Beide Greifstrategien sind von Hand geschrieben, keine gelernte Policy.

Ausgabe pro Episode im "folder"-Format, das umi_to_lerobot.py liest:
  episode_000/camera.mp4, tactile_left.mp4, tactile_right.mp4, lowdim.npz, task.txt, meta.json
lowdim.npz enthaelt zusaetzlich tactile_force (T,6): links [Fn, Ft_x, Ft_y], rechts [Fn, Ft_x, Ft_y] in N.

  MUJOCO_GL=egl python umi_sim.py --out sim_raw --episodes 20 --strategy tactile
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

FPS = 30
SIM_DT = 1 / 600
SUBSTEPS = int(round(1 / (FPS * SIM_DT)))
FINGER_MAX = 0.06          # halbe Oeffnung in m -> max. 120 mm Oeffnung
WRIST_FOVY = 120           # Pinhole-Rendering, danach Fisheye-Verzerrung
KP = 600.0                 # Steifigkeit des Fingerantriebs in N/m
F_MAX = 40.0               # Kraftgrenze des Antriebs in N
PAD_HALF = (0.012, 0.016)  # halbe Breite/Hoehe des Gel-Pads (x, z) in m
TAC_W, TAC_H = 160, 120    # Taktilbild (4:3 wie 640x480 beim Xense)
SLIP_THRESH = 0.003        # 3 mm Relativbewegung pro Frame (90 mm/s) = Objekt faellt heraus
INCIPIENT = 0.7           # Teilschlupf: Scherung/Normalkraft > 70 % der Haftreibung (Gel-Sensoren sehen das am Kontaktrand)
PAD_MU = 0.3
VISION_SQUEEZE = 0.008     # Vorspannung pro Finger beim Greifen ohne Tastsinn (m)

OBJ_COLOR = "0.843 0.149 0.239 1"   # Akzent-Rot D7263D


def _object_xml(obj: dict) -> str:
    if obj["type"] == "box":
        g = f'type="box" size="{obj["sx"]} {obj["sy"]} {obj["sz"]}"'
    elif obj["type"] == "cylinder":
        g = f'type="cylinder" size="{obj["r"]} {obj["sz"]}"'
    else:
        g = f'type="sphere" size="{obj["r"]}"'
    return f"""
    <body name="object" pos="{obj['x']} {obj['y']} {obj['z0']}" euler="0 0 {obj['yaw']}">
      <freejoint name="object_free"/>
      <geom name="object" {g} material="obj" mass="{obj['mass']}" friction="{obj['mu']} 0.01 0.001" condim="4"/>
    </body>"""


def build_xml(obj: dict | None) -> str:
    pad_geom = (f'type="box" size="{PAD_HALF[0]} 0.003 {PAD_HALF[1]}" material="gel" group="3" '
                f'solref="0.004 1" solimp="0.9 0.97 0.002" friction="{PAD_MU} 0.01 0.001" condim="4"')
    return f"""
<mujoco model="xense_umi_sim">
  <compiler angle="radian"/>
  <option timestep="{SIM_DT}" cone="elliptic" impratio="50" noslip_iterations="4" integrator="implicitfast"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096" offsamples="8" numslices="96" numstacks="64"/>
    <headlight ambient="0.2 0.2 0.2" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <map znear="0.001"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.12 0.12 0.13" rgb2="0 0 0" width="512" height="512"/>
    <texture name="tbl" type="2d" builtin="checker" rgb1="0.72 0.72 0.74" rgb2="0.68 0.68 0.70" width="512" height="512"/>
    <material name="table" texture="tbl" texrepeat="8 8" reflectance="0.05"/>
    <material name="dark" rgba="0.13 0.13 0.14 1" specular="0.4" shininess="0.6"/>
    <material name="mid" rgba="0.43 0.43 0.45 1" specular="0.3"/>
    <material name="light" rgba="0.86 0.86 0.88 1" specular="0.3"/>
    <material name="gel" rgba="0.75 0.80 0.85 0.85" specular="0.6" shininess="0.9"/>
    <material name="obj" rgba="{OBJ_COLOR}" specular="0.3" shininess="0.4"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.6 -0.6 1.2" dir="-0.5 0.5 -1" diffuse="0.6 0.6 0.6" specular="0.2 0.2 0.2" castshadow="true"/>
    <light name="fill" pos="-0.6 0.4 1.0" dir="0.5 -0.3 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom name="table" type="plane" size="1 1 0.01" material="table" friction="0.8 0.005 0.0001"/>
    <camera name="scene" pos="0.42 -0.42 0.36" xyaxes="0.707 0.707 0 -0.32 0.32 0.89" fovy="40"/>
    <camera name="side" pos="0 -0.55 0.14" xyaxes="1 0 0 0 0.15 0.99" fovy="40"/>

    <body name="target" mocap="true" pos="0 0 0.3"/>

    <body name="gripper" pos="0 0 0.3" gravcomp="1">
      <freejoint name="gripper_free"/>
      <inertial pos="0 0 0.03" mass="0.6" diaginertia="0.002 0.002 0.002"/>
      <!-- Gehaeuse (Gruppe 2: fuer die Handgelenk-Kamera ausgeblendet, damit sie nicht in ihr eigenes Gehaeuse schaut) -->
      <geom name="body" type="box" size="0.022 0.065 0.014" pos="0 0 0.066" material="dark" contype="0" conaffinity="0" group="2"/>
      <geom name="rail" type="box" size="0.008 0.07 0.004" pos="0 0 0.049" material="mid" contype="0" conaffinity="0" group="2"/>
      <geom name="handle" type="capsule" fromto="0.012 0 0.085 0.065 0 0.175" size="0.017" material="mid" contype="0" conaffinity="0" group="2"/>
      <geom name="trigger" type="box" size="0.004 0.006 0.016" pos="0.052 0 0.105" euler="0 0.5 0" material="light" contype="0" conaffinity="0" group="2"/>
      <geom name="cam_housing" type="box" size="0.016 0.022 0.016" pos="0.036 0 0.058" material="dark" contype="0" conaffinity="0" group="2"/>
      <geom name="lens" type="cylinder" size="0.011 0.004" pos="0.036 0 0.040" material="mid" contype="0" conaffinity="0" group="2"/>
      <camera name="wrist" pos="0.036 0 0.036" xyaxes="0 -1 0 0.94 0 -0.342" fovy="{WRIST_FOVY}"/>
      <camera name="hero" pos="0.24 -0.30 0.10" xyaxes="0.78 0.62 0 -0.12 0.15 0.98" fovy="35"/>
      <body name="finger_l" pos="0 0 0" gravcomp="1">
        <joint name="finger_l" type="slide" axis="0 1 0" range="0 {FINGER_MAX}" damping="2" armature="0.01"/>
        <geom name="finger_l" type="box" size="0.013 0.004 0.03" pos="0 0.016 0.02" material="light" mass="0.03"/>
        <geom name="sensor_l" type="box" size="0.016 0.008 0.019" pos="0 0.011 -0.008" material="dark" mass="0.02"/>
        <geom name="pad_l" {pad_geom} pos="0 0 -0.012" mass="0.005"/>
        <camera name="tac_l" pos="0 0.004 -0.012" xyaxes="1 0 0 0 0 -1" projection="orthographic" fovy="{2*PAD_HALF[1]}"/>
      </body>
      <body name="finger_r" pos="0 0 0" gravcomp="1">
        <joint name="finger_r" type="slide" axis="0 -1 0" range="0 {FINGER_MAX}" damping="2" armature="0.01"/>
        <geom name="finger_r" type="box" size="0.013 0.004 0.03" pos="0 -0.016 0.02" material="light" mass="0.03"/>
        <geom name="sensor_r" type="box" size="0.016 0.008 0.019" pos="0 -0.011 -0.008" material="dark" mass="0.02"/>
        <geom name="pad_r" {pad_geom} pos="0 0 -0.012" mass="0.005"/>
        <camera name="tac_r" pos="0 -0.004 -0.012" xyaxes="-1 0 0 0 0 -1" projection="orthographic" fovy="{2*PAD_HALF[1]}"/>
      </body>
    </body>

    {_object_xml(obj) if obj is not None else ""}
  </worldbody>
  <equality>
    <weld body1="gripper" body2="target" solref="0.01 1"/>
  </equality>
  <contact>
    <exclude body1="gripper" body2="finger_l"/>
    <exclude body1="gripper" body2="finger_r"/>
    <exclude body1="finger_l" body2="finger_r"/>
  </contact>
  <actuator>
    <position name="finger_l" joint="finger_l" kp="{KP}" kv="20" forcerange="{-F_MAX} {F_MAX}" ctrlrange="0 {FINGER_MAX}"/>
    <position name="finger_r" joint="finger_r" kp="{KP}" kv="20" forcerange="{-F_MAX} {F_MAX}" ctrlrange="0 {FINGER_MAX}"/>
  </actuator>
</mujoco>
"""


def sample_object(rng: np.random.Generator, fragile: bool) -> dict:
    t = rng.choice(["box", "cylinder", "sphere"], p=[0.45, 0.35, 0.2])
    o = dict(type=str(t), x=float(rng.uniform(-0.06, 0.06)), y=float(rng.uniform(-0.06, 0.06)),
             yaw=float(rng.uniform(-np.pi / 2, np.pi / 2)) if t == "box" else 0.0,
             mass=float(rng.uniform(0.05, 0.35)), mu=float(rng.uniform(0.35, 1.0)))
    if t == "box":
        o.update(sx=float(rng.uniform(0.02, 0.035)), sy=float(rng.uniform(0.015, 0.035)), sz=float(rng.uniform(0.025, 0.045)))
        o["half_width"], o["half_height"] = o["sy"], o["sz"]
    elif t == "cylinder":
        o.update(r=float(rng.uniform(0.015, 0.035)), sz=float(rng.uniform(0.025, 0.05)))
        o["half_width"], o["half_height"] = o["r"], o["sz"]
    else:
        o.update(r=float(rng.uniform(0.02, 0.035)))
        o["half_width"], o["half_height"] = o["r"], o["r"]
    o["z0"] = o["half_height"] + 0.0005
    # Bruchgrenze in N: zerbrechlich (z. B. Erdbeere, Becher) oder robust
    o["crush_force"] = float(rng.uniform(6, 12)) if fragile else 1e9
    return o


def min_jerk(a, b, s):
    s = np.clip(s, 0, 1)
    return a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def _bezier(a, b, c, s):
    return (1 - s) ** 2 * a + 2 * s * (1 - s) * b + s ** 2 * c


def yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    ang = 2 * np.arccos(np.clip(q[0], -1, 1))
    s = np.sqrt(max(1 - q[0] ** 2, 1e-12))
    return q[1:] / s * ang if ang > 1e-6 else np.zeros(3)


class TactileRenderer:
    """Macht aus Tiefenbild + Kontaktkraft ein GelSight-aehnliches Taktilbild."""

    def __init__(self, model):
        self.r = mujoco.Renderer(model, TAC_H, TAC_W)
        self.r.enable_depth_rendering()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1
        self.opt.geomgroup[3] = 0       # Pad selbst ausblenden
        yy, xx = np.mgrid[0:TAC_H, 0:TAC_W]
        self.markers = [(y, x) for y in np.linspace(TAC_H * 0.1, TAC_H * 0.9, 7) for x in np.linspace(TAC_W * 0.09, TAC_W * 0.91, 9)]
        self.yy, self.xx = yy, xx
        # Gel-Grundfarbe mit leichtem Verlauf (wie die Beleuchtung im Sensor)
        base = np.zeros((TAC_H, TAC_W, 3), np.float32)
        base[..., 0] = 0.72 + 0.06 * xx / TAC_W
        base[..., 1] = 0.74 + 0.04 * yy / TAC_H
        base[..., 2] = 0.80
        self.base = base
        # feine, pro Objekt zufaellige Oberflaechenstruktur (Tiefpass-Rauschen)
        tr = np.random.default_rng(int(model.nbody * 7919 + model.ngeom)).normal(0, 1, (TAC_H, TAC_W))
        self.texture = 0.04 * _blur(tr, 6) / (np.std(_blur(tr, 6)) + 1e-9)

    def render(self, data, cam: str, fn: float, shear_px: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
        self.r.update_scene(data, camera=cam, scene_option=self.opt)
        depth = self.r.render()                      # Abstand in m ab Pad-Rueckseite
        surface = 0.007                              # Pad-Oberflaeche (Kamera sitzt 4 mm dahinter + 3 mm Pad)
        prox = np.clip((surface + 0.0015 - depth) / 0.003, 0, 1)    # 0..1, 1 = tief eingedrueckt
        contact = fn > 0.05
        # Eindruecktiefe waechst mit der Kraft (wie bei TACTO: Kraft -> Eindruecktiefe), max. ca. 1 mm
        gain = (0.35 + 0.65 * np.clip(fn / 10.0, 0, 1)) if contact else 0.15 * (prox > 0.9)
        h = prox * gain * (1.0 + self.texture)      # Oberflaechenstruktur des Objekts drueckt sich ab
        h = _blur(h, 2)
        gy, gx = np.gradient(h)
        img = self.base.copy()
        # drei farbige Lichter aus verschiedenen Richtungen (typischer GelSight-Look)
        img[..., 0] += 18.0 * gx
        img[..., 1] += 18.0 * gy
        img[..., 2] -= 12.0 * (gx + gy)
        img -= 0.32 * h[..., None] * np.array([1.0, 0.85, 0.6])
        # Marker, verschoben durch Scherkraft (staerker, wo Kontakt ist)
        for (my, mx) in self.markers:
            w = 0.3 + h[int(my), int(mx)]
            cy, cx = my + shear_px[1] * w, mx + shear_px[0] * w
            m = (self.yy - cy) ** 2 + (self.xx - cx) ** 2 < 4.5 * (TAC_W / 160) ** 2
            img[m] = (0.08, 0.08, 0.1)
        img += rng.normal(0, 0.01, img.shape)
        return (np.clip(img, 0, 1) * 255).astype(np.uint8), h


class Fisheye:
    """Equidistante Fisheye-Naeherung (r = f*theta) aus einem Weitwinkel-Pinhole-Bild.
    Xense UMI: ~190 Grad Fisheye. MuJoCo rendert nur Pinhole (<180 Grad), daher hier 120 Grad horizontal,
    Ecken ausserhalb des Sichtfelds werden schwarz (Vignette wie beim echten Fisheye)."""

    def __init__(self, model, out_wh=(320, 240), src=480, fovy_deg=WRIST_FOVY):
        self.r = mujoco.Renderer(model, src, src)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1
        self.opt.geomgroup[2] = 0
        W, H = out_wh
        half = np.deg2rad(fovy_deg / 2)
        f_p = (src / 2) / np.tan(half)
        f_e = (W / 2) / half
        v, u = np.mgrid[0:H, 0:W].astype(np.float32)
        du, dv = u - W / 2 + 0.5, v - H / 2 + 0.5
        r = np.hypot(du, dv) + 1e-6
        theta = r / f_e
        rp = f_p * np.tan(np.clip(theta, 0, np.deg2rad(89)))
        sx = src / 2 + du / r * rp
        sy = src / 2 + dv / r * rp
        self.valid = (theta < half * 1.12) & (sx >= 0) & (sx < src - 1) & (sy >= 0) & (sy < src - 1)
        self.sx = np.clip(sx, 0, src - 1.001); self.sy = np.clip(sy, 0, src - 1.001)

    def render(self, data, cam="wrist"):
        self.r.update_scene(data, camera=cam, scene_option=self.opt)
        img = self.r.render().astype(np.float32)
        x0, y0 = self.sx.astype(int), self.sy.astype(int)
        ax, ay = (self.sx - x0)[..., None], (self.sy - y0)[..., None]
        out = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay)
               + img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)
        out[~self.valid] = 0
        return out.astype(np.uint8)

    def close(self):
        self.r.close()


def hand_tremor(rng, n, fps=FPS):
    """Menschliche Handbewegung: physiologischer Tremor (8-12 Hz, ~0.3 mm) + langsames Driften (~2 mm)."""
    t = np.arange(n) / fps
    out = np.zeros((n, 3))
    for _ in range(3):
        f = rng.uniform(8, 12)
        out += rng.normal(0, 0.00015, 3) * np.sin(2 * np.pi * f * t[:, None] + rng.uniform(0, 2 * np.pi, 3))
    for _ in range(2):
        f = rng.uniform(0.2, 0.8)
        out += rng.normal(0, 0.001, 3) * np.sin(2 * np.pi * f * t[:, None] + rng.uniform(0, 2 * np.pi, 3))
    return out


def _blur(a, k):
    out = a.copy()
    for _ in range(k):
        out = (out + np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 5
    return out


def pad_forces(model, data, pad_id: int, obj_id: int, cam_xmat: np.ndarray) -> np.ndarray:
    """Summe der Kontaktkraft Objekt->Pad: [Normal, Scherung x_img, Scherung y_img] in N."""
    f6 = np.zeros(6)
    total = np.zeros(3)
    for i in range(data.ncon):
        c = data.contact[i]
        if {c.geom1, c.geom2} != {pad_id, obj_id}:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        frame = c.frame.reshape(3, 3)
        fw = frame.T @ f6[:3]                 # Kraft in Weltkoordinaten (auf geom2)
        if c.geom2 == pad_id:
            fw = -fw
        total += fw
    R = cam_xmat.reshape(3, 3)                # Spalten: Kamera-x, Kamera-y, Kamera-z (Blickrichtung -z)
    fn = abs(total @ R[:, 2])
    return np.array([fn, total @ R[:, 0], total @ R[:, 1]])


SHOW_ALL = mujoco.MjvOption()
SHOW_ALL.geomgroup[:] = 1


def run_episode(seed: int, strategy: str, fragile: bool, render_scene: bool = False, scene_cam: str = "scene",
                cam_wh=(320, 240), scene_wh=(1280, 720), render: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    obj = sample_object(rng, fragile)
    model = mujoco.MjModel.from_xml_string(build_xml(obj))
    data = mujoco.MjData(model)

    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("pad_l", "pad_r", "object")}
    cam_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("tac_l", "tac_r")}
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    grip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")

    cam_r = Fisheye(model, cam_wh) if render else None
    scene_r = mujoco.Renderer(model, scene_wh[1], scene_wh[0]) if render_scene else None
    tac = TactileRenderer(model) if render else None

    # Startpose des Greifers und Plan
    start = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.22, 0.28)])
    start_yaw = rng.uniform(-0.6, 0.6)
    grasp_yaw = obj["yaw"] + rng.normal(0, 0.03)
    obj_xy = np.array([obj["x"], obj["y"]]) + rng.normal(0, 0.003, 2)
    grasp_z = max(obj["half_height"] * 1.0 + 0.004, 0.032)      # Pad-Mitte etwa auf Objektmitte
    pre = np.array([*obj_xy, grasp_z + 0.12])
    grasp = np.array([*obj_xy, grasp_z])
    lift = grasp + np.array([0, 0, 0.15])
    true_w = obj["half_width"]
    open_q = min(true_w + rng.uniform(0.015, 0.025), FINGER_MAX)
    # Phasen in Sekunden
    # Phasendauern variieren wie bei echten Demonstrationen
    T_pre, T_down, T_close, T_lift, T_hold = (rng.uniform(1.0, 1.6), rng.uniform(0.7, 1.1), 1.0,
                                              rng.uniform(1.0, 1.4), 0.7)
    via = (start + pre) / 2 + np.array([*rng.normal(0, 0.03, 2), rng.uniform(0.0, 0.04)])
    t_end = T_pre + T_down + T_close + T_lift + T_hold
    vis_est = true_w + rng.normal(0, 0.003)                     # Breite aus dem Bild geschaetzt (+-3 mm)
    target_fn = 2.5                                           # Start-Zielkraft in N
    touched = False
    mu_eff = max(obj["mu"], PAD_MU)                             # MuJoCo nimmt das Maximum beider Reibwerte

    data.mocap_pos[0] = start
    data.mocap_quat[0] = yaw_to_quat(start_yaw)
    data.qpos[0:3] = start
    data.qpos[3:7] = yaw_to_quat(start_yaw)
    data.ctrl[:] = open_q
    data.qpos[model.jnt_qposadr[model.joint("finger_l").id]] = open_q
    data.qpos[model.jnt_qposadr[model.joint("finger_r").id]] = open_q
    mujoco.mj_forward(model, data)

    rec = {k: [] for k in ("camera", "tactile_left", "tactile_right", "scene", "eef_pos", "eef_rot",
                           "gripper", "tactile_force", "cmd_pos", "cmd_yaw", "cmd_grip", "obj_z", "rel_obj")}
    q_cmd = open_q
    max_fn = 0.0
    n_frames = int(t_end * FPS)
    tremor = hand_tremor(rng, n_frames)
    for k in range(n_frames):
        t = k / FPS
        # --- Plan: Pose
        if t < T_pre:
            s_ = t / T_pre
            p = _bezier(start, via, pre, min_jerk(0.0, 1.0, s_)); yaw = min_jerk(start_yaw, grasp_yaw, s_)
        elif t < T_pre + T_down:
            p = min_jerk(pre, grasp, (t - T_pre) / T_down); yaw = grasp_yaw
        elif t < T_pre + T_down + T_close:
            p = grasp; yaw = grasp_yaw
        else:
            p = min_jerk(grasp, lift, (t - T_pre - T_down - T_close) / T_lift); yaw = grasp_yaw
        # --- Plan: Greifer
        closing = t >= T_pre + T_down
        fl = rec["tactile_force"][-1] if rec["tactile_force"] else np.zeros(6)
        fn_now = min(fl[0], fl[3])
        if closing:
            fn_mean = 0.5 * (fl[0] + fl[3])
            ft_mean = 0.5 * (np.hypot(fl[1], fl[2]) + np.hypot(fl[4], fl[5]))
            if strategy == "tactile":
                # Kraftregelung mit Tastsinn: schnell anfahren bis Kontakt, dann Normalkraft auf Ziel regeln.
                # Rutsch-Erkennung: wird Scherkraft/Normalkraft zu gross, Zielkraft erhoehen.
                q_act = 0.5 * rec["gripper"][-1][0] if rec["gripper"] else q_cmd
                if fn_mean < 0.2 and not touched:
                    # nie weiter als 5 mm vor die echte Fingerposition, sonst schlaegt der Finger auf
                    q_cmd = max(q_cmd - 0.0015, q_act - 0.005, 0.0)
                else:
                    touched = True
                    lifting = t >= T_pre + T_down + T_close
                    # Rutschen = Objekt bewegt sich relativ zum Pad. Echte Gel-Sensoren sehen das an den Markern.
                    moving = len(rec["rel_obj"]) > 1 and np.linalg.norm(rec["rel_obj"][-1] - rec["rel_obj"][-2]) > SLIP_THRESH
                    near_limit = fn_mean > 0.3 and ft_mean / fn_mean > INCIPIENT * mu_eff
                    slipping = moving or near_limit
                    if lifting and slipping:
                        target_fn = min(target_fn + 0.5, 15.0)
                    q_cmd = float(np.clip(q_cmd - 0.0004 * (target_fn - fn_mean), 0.0, FINGER_MAX))
            else:
                # Nur Kamera: auf die geschaetzte Breite minus fester Vorspannung schliessen.
                q_cmd = max(q_cmd - 0.004, vis_est - VISION_SQUEEZE)
        # Tremor: nur waehrend Greifen und Halten gedaempft (Hand stuetzt sich ab)
        damp = 0.4 if closing and t < T_pre + T_down + T_close else 1.0
        data.mocap_pos[0] = p + tremor[k] * damp
        data.mocap_quat[0] = yaw_to_quat(yaw)
        data.ctrl[:] = q_cmd
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)

        # --- Messen
        fL = pad_forces(model, data, ids["pad_l"], ids["object"], data.cam_xmat[cam_ids["tac_l"]])
        fR = pad_forces(model, data, ids["pad_r"], ids["object"], data.cam_xmat[cam_ids["tac_r"]])
        max_fn = max(max_fn, fL[0], fR[0])
        px_per_N = 4.0
        if render:
            imgL, _ = tac.render(data, "tac_l", fL[0], fL[1:] * px_per_N, rng)
            imgR, _ = tac.render(data, "tac_r", fR[0], fR[1:] * px_per_N, rng)
            rec["camera"].append(cam_r.render(data))
            rec["tactile_left"].append(imgL)
            rec["tactile_right"].append(imgR)
        if scene_r is not None:
            scene_r.update_scene(data, camera=scene_cam, scene_option=SHOW_ALL)
            rec["scene"].append(scene_r.render().copy())
        rec["eef_pos"].append(data.xpos[grip_body].copy())
        rec["eef_rot"].append(quat_to_axis_angle(data.xquat[grip_body].copy()))
        qa = model.jnt_qposadr
        rec["gripper"].append([data.qpos[qa[model.joint("finger_l").id]] + data.qpos[qa[model.joint("finger_r").id]]])
        rec["tactile_force"].append(np.concatenate([fL, fR]))
        rec["cmd_pos"].append(p.copy()); rec["cmd_yaw"].append(yaw); rec["cmd_grip"].append(2 * q_cmd)
        rec["obj_z"].append(data.xpos[obj_body][2])
        Rg = data.xmat[grip_body].reshape(3, 3)
        rec["rel_obj"].append(Rg.T @ (data.xpos[obj_body] - data.xpos[grip_body]))

    lifted = rec["obj_z"][-1] > obj["half_height"] + 0.08
    crushed = max_fn > obj["crush_force"]
    out = {k: np.asarray(v) for k, v in rec.items() if len(v)}
    out["meta"] = dict(seed=seed, strategy=strategy, fragile=fragile, object=obj, lifted=bool(lifted),
                       crushed=bool(crushed), success=bool(lifted and not crushed), max_normal_force=float(max_fn),
                       target_force=float(target_fn), fps=FPS)
    for r in (cam_r, scene_r, tac.r if tac else None):
        if r is not None:
            r.close()
    return out


TASKS = {"box": "pick up the red box", "cylinder": "pick up the red cylinder", "sphere": "pick up the red ball"}


def write_mp4(path: Path, frames: np.ndarray, fps: int = FPS):
    import imageio.v3 as iio
    iio.imwrite(path, frames, fps=fps, codec="libx264", plugin="pyav", out_pixel_format="yuv420p") \
        if _has_av() else _imageio_ffmpeg(path, frames, fps)


def _has_av():
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


def _imageio_ffmpeg(path, frames, fps):
    import imageio
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    for f in frames:
        w.append_data(f)
    w.close()


def save_episode(ep: dict, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    write_mp4(d / "camera.mp4", ep["camera"])
    write_mp4(d / "tactile_left.mp4", ep["tactile_left"])
    write_mp4(d / "tactile_right.mp4", ep["tactile_right"])
    np.savez(d / "lowdim.npz", eef_pos=ep["eef_pos"], eef_rot=ep["eef_rot"], gripper=ep["gripper"],
             tactile_force=ep["tactile_force"], obj_z=ep["obj_z"])
    (d / "task.txt").write_text(TASKS[ep["meta"]["object"]["type"]])
    (d / "meta.json").write_text(json.dumps(ep["meta"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--strategy", choices=["tactile", "vision"], default="tactile")
    ap.add_argument("--fragile", action="store_true", help="Objekte mit Bruchgrenze (7-12 N)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-failed", action="store_true", help="auch fehlgeschlagene Episoden speichern")
    ap.add_argument("--no-save", action="store_true", help="nur Erfolgsquote messen")
    a = ap.parse_args()
    results, n_saved = [], 0
    for i in range(a.episodes):
        ep = run_episode(a.seed + i, a.strategy, a.fragile, render=not a.no_save)
        m = ep["meta"]
        results.append(m)
        print(f"ep {i:03d} {m['object']['type']:8s} lifted={m['lifted']} crushed={m['crushed']} "
              f"Fmax={m['max_normal_force']:.1f}N")
        if not a.no_save and (m["success"] or a.keep_failed):
            save_episode(ep, a.out / f"episode_{n_saved:03d}")
            n_saved += 1
    sr = np.mean([r["success"] for r in results])
    summary = dict(strategy=a.strategy, fragile=a.fragile, episodes=a.episodes, success_rate=float(sr),
                   lifted=float(np.mean([r["lifted"] for r in results])),
                   crushed=float(np.mean([r["crushed"] for r in results])), saved=n_saved)
    print(json.dumps(summary))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"summary_{a.strategy}{'_fragile' if a.fragile else ''}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
