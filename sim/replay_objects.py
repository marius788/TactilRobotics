"""Kinematische Requisiten für die beiden XTac-Aufnahmen. Maße in Metern."""
import csv
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def vec(a):
    return " ".join(f"{x:.8g}" for x in a)


def box(body, center, half, color):
    ET.SubElement(body, "geom", type="box", pos=vec(center), size=vec(half),
                  rgba=color+" 1", contype="0", conaffinity="0")


def movable(world, name):
    return ET.SubElement(world, "body", name=name, mocap="true")


def cube_xml(world):
    # 2 x 2 x 2, zwei Schichten um die gemeinsame lokale X-Achse.
    colors = ((".07 .28 .9", ".06 .75 .32"), (".95 .08 .18", "1 .39 .015"),
              ("1 .8 .02", ".98 .98 .98"))
    # Zwei Vierteldrehungen als Beispiel für einen gemischten Startzustand.
    around_x = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    around_y = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    for i, side in ((-1, "right_layer"), (1, "left_layer")):
        body = movable(world, side)
        for j in (-1, 1):
            for k in (-1, 1):
                signs = (i, j, k)
                corner = np.array(signs)
                p = corner * .013
                source = around_x if i > 0 else np.eye(3, dtype=int)
                if (source @ corner)[1] > 0:
                    source = around_y @ source
                box(body, p, [.0129]*3, ".035 .04 .06")
                for axis, sign in enumerate(signs):
                    normal = np.eye(3)[axis] * sign
                    half = np.full(3, .0117)
                    half[axis] = .00035
                    face = source @ normal
                    box(body, p + normal*.013, half, colors[np.argmax(abs(face))][int(face.sum() > 0)])


def lettering():
    """Schriftzüge in kurzen, einzeln löschbaren Strichen, lokal auf der Tafel."""
    letters = [
        [[(0,1),(.82,1)],[(.41,1),(.41,0)]],
        [[(.55,.51),(.4,.63),(.22,.61),(.08,.48),(.03,.23),(.11,.05),(.28,.03),(.52,.24)],
         [(.57,.63),(.51,.04),(.64,.02)]],
        [[(.54,.52),(.43,.62),(.23,.61),(.08,.5),(.02,.29),(.06,.12),(.22,.03),(.4,.05),(.55,.18)]],
        [[(.26,.9),(.18,.18),(.22,.04),(.36,.02),(.46,.1)],[(.03,.58),(.48,.61)]],
        [[(.1,.62),(.04,.01)],[(.13,.87),(.13,.91)]],
        [[(.12,1),(.02,.13),(.06,.03),(.19,.01)]],
        [[(.05,.3),(.39,.36),(.51,.48),(.46,.6),(.3,.64),(.14,.54),(.04,.38),
          (.02,.21),(.1,.07),(.27,.02),(.47,.09),(.57,.19)]],
    ]
    strokes = []
    offset = 0.
    for letter in letters:
        for path in letter:
            for a, b in zip(path, path[1:]):
                count = int(np.ceil(np.linalg.norm(np.subtract(b, a)) / .10))
                pts = np.linspace(a, b, count+1) + (offset, 0)
                strokes.extend(zip(pts[:-1], pts[1:]))
        offset += max(x for path in letter for x, _ in path) + .13
    yz = (np.asarray(strokes) - [(offset-.13)/2, .47]) * [-.079, .098]
    return np.concatenate([np.full((*yz.shape[:-1], 1), -.0017), yz], axis=-1)


INK = lettering()


def board_xml(world):
    board = movable(world, "board")
    black = ".075 .10 .13"
    box(board, [.012, 0, .46], [.012, .64, .46], ".86 .89 .90")
    for sign in (-1, 1):
        box(board, [.004, sign*.65, .46], [.019, .011, .48], black)
        box(board, [.004, 0, .46+sign*.47], [.019, .65, .01], black)
        box(board, [.012, sign*.55, -.32], [.018, .015, .32], black)
    box(board, [-.048, 0, -.007], [.06, .59, .007], ".27 .32 .37")
    text = movable(world, "writing")
    for i, line in enumerate(INK):
        ET.SubElement(text, "site", name=f"ink{i}", type="capsule", fromto=vec(line.ravel()),
                      size=".0022", rgba=".04 .08 .15 1")
    eraser = movable(world, "eraser")
    box(eraser, [0, 0, 0], [.013, .0245, .058], ".065 .09 .13")
    box(eraser, [.016, 0, 0], [.003, .025, .059], ".26 .3 .35")
    box(eraser, [-.014, 0, 0], [.002, .019, .053], ".10 .23 .33")
    for z in (-.04, -.033, .033, .04):
        box(eraser, [-.016, 0, z], [.001, .018, .0015], ".39 .50 .57")


def contact_ranges(task, total_episodes=None):
    """Optionale lokale Taktilauswertung aus analyze_tactile.py bzw. check_board.py."""
    folder = "taktil" if task == "magiccube" else "board"
    path = Path(__file__).resolve().parents[1] / "outputs" / folder / "kontakte.csv"
    result = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                group = result.setdefault((int(row["episode_index"]), row["side"]), [])
                group.append((int(row["start_frame"]), int(row["stop_exclusive_frame"])-1))
        if total_episodes is not None and result:
            if max(ep for ep, _ in result) + 1 != total_episodes:
                return {}
    return result


def holding(block, contacts, n):
    """Erstes Anheben bis zum Absetzen. Kurzes Nachgreifen bleibt Teil des Transports."""
    z = block[:, 1, 2]
    gap = block[:, 1, 9]
    low = np.flatnonzero(z < z.min() + .075)
    closed = low[(gap[low] > .26) & (gap[low] < .38)]
    a, b = (closed if len(closed) >= 2 else low)[[0, -1]]
    spans = contacts.get((n, "right"), [])
    if spans:
        start, stop = spans[0][0], spans[-1][1]
        if 0 <= start < stop < len(z):
            if z[start] < z.min() + .075:
                a = start
            if z[stop] < z.min() + .075:
                b = stop
    if a >= b or z[a:b+1].max() < z.min()+.12:
        raise ValueError(f"Keine plausible Transportphase in Episode {n}")
    return a, b


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def basis(x, y):
    x = unit(x)
    z = unit(np.cross(x, y))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def twist(angle):
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros((len(angle), 3, 3))
    r[:, 0, 0] = 1
    r[:, 1, 1] = r[:, 2, 2] = c
    r[:, 1, 2], r[:, 2, 1] = -s, s
    return r


@dataclass
class Props:
    start: int
    stop: int
    pos: np.ndarray
    quat: np.ndarray
    bodies: np.ndarray
    ink: np.ndarray | None = None
    ink_ids: np.ndarray | None = None

    def place(self, model, data, k):
        data.mocap_pos[self.bodies] = self.pos[k]
        data.mocap_quat[self.bodies] = self.quat[k]
        if self.ink is not None:
            model.site_rgba[self.ink_ids, 3] = self.ink[k]


def props(model, count, a, b, bodies, ink=None):
    pos = np.zeros((count, len(bodies), 3))
    quat = np.zeros((count, len(bodies), 4))
    mocap_ids = np.array([model.body(name).mocapid[0] for name in bodies])
    for j, (xyz, mat) in enumerate(bodies.values()):
        pos[:, j] = xyz
        for k, r in enumerate(np.broadcast_to(mat, (count, 3, 3))):
            mujoco.mju_mat2Quat(quat[k, j], r.ravel())
    ids = np.array([model.site(f"ink{i}").id for i in range(len(INK))]) if ink is not None else None
    return Props(a, b, pos, quat, mocap_ids, ink, ids)


def cube_motion(model, block, tcp, contacts, n):
    a, b = holding(block, contacts, n)
    t = np.arange(len(tcp))
    held = t.clip(a, b)
    right = block[held, 1]
    center = tcp[held, 1].copy()
    # Bei Tischhöhe ruht der Würfel auf einer Fläche. In der Luft definiert
    # die rechte Hand seine Lage, beim gemeinsamen Drehen helfen beide Hände.
    weight = np.clip((center[:, 2]-.045)/.14, 0, 1)
    weight *= np.clip(np.minimum(t-a, b-t) / 5., 0, 1)
    both = np.clip((.065-np.linalg.norm(tcp[:, 0]-tcp[:, 1], axis=1))/.035, 0, 1) * weight
    center += .5*both[:, None]*(tcp[:, 0]-center)
    direction = right[:, 3:6] - both[:, None]*block[:, 0, 3:6]
    upright = direction.copy()
    upright[:, 2] = 0
    flat = basis(upright, np.cross([0, 0, 1], upright))
    rot = basis(direction*weight[:, None] + flat[:, :, 0]*(1-weight[:, None]),
                right[:, 6:9]*weight[:, None] + flat[:, :, 1]*(1-weight[:, None]))
    lift = np.clip(np.minimum(t-a, b-t) / 4., 0, 1)
    center[:, 2] = np.maximum(.0264*np.abs(rot[:, 2]).sum(axis=1), .0264 + lift*(center[:, 2]-.0354))
    left = contacts.get((n, "left"), [])
    close = np.flatnonzero((both > .6) & (block[:, 0, 9] < .4))
    turn = np.zeros(len(t))
    if left or len(close):
        start, stop = left[0] if left else (close[0], close[-1])
        if a <= start < stop <= b:
            axis = block[:, 0, 6:9]
            angle = np.unwrap(np.arctan2((axis*rot[:, :, 2]).sum(axis=1), (axis*rot[:, :, 1]).sum(axis=1)))
            turn = angle[t.clip(start, stop)] - angle[start]
            # Die Schicht rastet nach dem Loslassen in die nächste Vierteldrehung ein.
            snap = np.rint(turn[stop] / (np.pi/2)) * (np.pi/2)
            turn += (snap-turn[stop])*np.clip((t-stop)/5, 0, 1)
    return props(model, len(tcp), a, b, {"right_layer": (center, rot),
                                         "left_layer": (center, rot @ twist(turn))})


def board_motion(model, block, tcp, contacts, n):
    a, b = holding(block, contacts, n)
    t = np.arange(len(tcp))
    held = t.clip(a, b)
    p = tcp[:, 1]
    # Die Tafelhöhe schwankt zwischen den Aufnahmen. Als Wischen zählt das obere
    # Drittel des Anhebens, höchstens ab 0,46 m über der Ablage.
    height = p[:, 2] - p[:, 2].min()
    high = (t >= a) & (t <= b) & (height > min(.46, .67*height[a:b+1].max()))
    wiping = p[high]
    if len(wiping) < 5:
        raise ValueError(f"Keine Wischbewegung in Episode {n}")
    # Senkrechte Ebene aus der seitlichen Bahn am Board. An- und Abfahrt ausblenden.
    slope, intercept = np.polyfit(wiping[:, 1], wiping[:, 0], 1)
    on_board = wiping[:, 0] > slope*wiping[:, 1]+intercept-.014
    slope = np.polyfit(wiping[on_board, 1], wiping[on_board, 0], 1)[0]
    frame = basis([1, -slope, 0], [slope, 1, 0])
    local = p @ frame
    band = local[high][on_board]
    face = np.median(band[:, 0]) + .009
    mid = np.quantile(band[:, 1], [.04, .96]).mean()
    tray = min(p[a, 2], p[b, 2]) - .058
    board = np.array([face, mid, tray]) @ frame.T
    word = np.array([face, mid, np.median(band[:, 2])]) @ frame.T

    # Die Filzseite liegt bei Tafelkontakt flach auf. Die Neigung des
    # Wischers folgt der projizierten Öffnungsachse, am Ablageort steht er.
    pos = local[held].copy()
    distance = face - pos[:, 0] - .009
    near = abs(distance) < .024
    pos[:, 0] = np.minimum(pos[:, 0]-.010, face-.019)
    pos[near, 0] = face-.019
    pos[:, 2] = np.maximum(pos[:, 2], tray+.058)
    pos[(t < a) | (t > b), 2] = tray+.058
    roll = block[held, 1, 6:9] @ frame
    angle = np.arctan2(roll[:, 2], roll[:, 1]) * np.clip((pos[:, 2]-tray-.058)/.15, 0, 1)
    rot = frame @ twist(angle)
    pos = pos @ frame.T

    # Schnitt von Strichmitten mit der gedrehten Filzfläche, danach bleibt die Tinte weg.
    centers = INK.mean(axis=1) @ frame.T + word
    relative = (centers[None] - pos[:, None]) @ rot
    passed = high[:, None] & near[:, None] & (abs(relative[:, :, 1]) <= .026) & (abs(relative[:, :, 2]) <= .060)
    ink = ~np.logical_or.accumulate(passed, axis=0)
    return props(model, len(tcp), a, b, {"board": (board, frame), "writing": (word, frame),
                                         "eraser": (pos, rot)}, ink)
