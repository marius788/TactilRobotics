"""Zwei originale, kinematisch geführte Xense XTac-UMI G1 Master in einer Szene."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


MASTER = Path(__file__).resolve().parent / "xtac" / "ros" / "taccap_master_description"
SIDES = ("left", "right")


def add_hand(xml, side):
    path = MASTER / "mjcf" / f"{side}.xml"
    source = ET.parse(path)
    # Der Hersteller verwendet in beiden Dateien dieselben lokalen Mesh- und
    # Site-Namen. Nur im zusammengesetzten Modell einen Namensraum ergänzen.
    for asset in source.find("asset"):
        if asset.tag == "mesh":
            asset.set("name", side + "_" + asset.get("name"))
            asset.set("file", (path.parent / asset.get("file")).resolve().as_posix())
        xml.find("asset").append(asset)
    for value in source.find("custom"):
        value.set("name", side + "_" + value.get("name"))
        xml.find("custom").append(value)
    for body in source.find("worldbody"):
        for geom in body.iter("geom"):
            geom.set("mesh", side + "_" + geom.get("mesh"))
        for site in body.iter("site"):
            site.set("name", side + "_" + site.get("name"))
        xml.find("worldbody").append(body)


def rotations(state):
    """mirrored-v1 mit +X zur Spitze auf die +Z-Werkzeugachse des Master abbilden."""
    x, y = state[..., 3:6], state[..., 6:9]
    if (not np.allclose(np.linalg.norm(state[..., 3:9].reshape(-1, 3), axis=-1), 1, atol=.001)
            or np.max(np.abs((x*y).sum(axis=-1))) > .001):
        raise ValueError("Keine orthonormalen 6D-Rotationen")
    z = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y - (y*z).sum(axis=-1, keepdims=True) * z
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    y[:, 0] *= -1
    return np.stack((np.cross(y, z), y, z), axis=-1)


def make_trajectory(model, state):
    """Alle MJCF-Mocap-Körper aus TCP, starren lokalen Offsets und Fingerwinkeln führen."""
    def numeric(name):
        idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name)
        if idx < 0:
            raise ValueError(f"Fehlende Modellangabe: {name}")
        start = model.numeric_adr[idx]
        return model.numeric_data[start:start + model.numeric_size[idx]]

    rotation = rotations(state)
    tcp = state[..., :3].copy()
    origin = np.median(tcp.reshape(-1, 3), axis=0)
    origin[2] = tcp[..., 2].min() - .035
    tcp -= origin
    poses = np.zeros((len(state), model.nmocap, 7))
    poses[:, :, 3] = 1
    for j, side in enumerate(SIDES):
        r = rotation[:, j]
        base = tcp[:, j] - r @ model.body(f"{side}_eef_link").pos
        base_quat = np.empty((len(state), 4))
        for k, mat in enumerate(r):
            mujoco.mju_mat2Quat(base_quat[k], mat.ravel())
        limit = numeric(f"{side}_master_opening_limit")[0]
        axis = numeric(f"{side}_master_finger_axis")
        signs = numeric(f"{side}_master_finger_signs")
        fingers = dict(zip((side+"_right_link", side+"_left_link"), signs))
        for i in range(1, model.nbody):
            body = model.body(i)
            if not (body.name.startswith(side + "_") and body.name.endswith("_link")):
                continue
            idx = body.mocapid[0]
            if idx < 0:
                raise ValueError(f"Kein Mocap-Link: {body.name}")
            poses[:, idx, :3] = base + r @ body.pos
            local = np.broadcast_to(body.quat, base_quat.shape)
            if body.name in fingers:
                half_angle = .5 * fingers[body.name] * limit * state[:, j, 9]
                local = np.column_stack((np.cos(half_angle), np.sin(half_angle)[:, None]*axis))
            for k, quat in enumerate(base_quat):
                mujoco.mju_mulQuat(poses[k, idx, 3:], quat, local[k])
    return poses, tcp
