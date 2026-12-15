"""Zweihändiges MuJoCo-Replay eines XTac-UMI-G1-Datensatzes (LeRobot v3: ZIP, Ordner oder Hugging Face).

Ohne Optionen werden alle Frames in MuJoCo geprüft. --viewer öffnet die
3D-Ansicht, --video erzeugt einen synchronen Vergleich mit den Messbildern.
"""
import argparse
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

if __package__:
    from . import umi_sim, replay_objects, replay_video
    from .xtac_model import add_hand, make_trajectory, rotations
else:
    import umi_sim, replay_objects, replay_video
    from xtac_model import add_hand, make_trajectory, rotations
import mujoco


SIDES = ("left", "right")
# Farben in RGB für die Anzeigen
COLORS = ((49, 197, 184), (255, 149, 65))
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "Data"
HF_BOARD_REPO = "ma2435/xtac-umi-whiteboard"


class DirSource:
    """LeRobot-v3-Ordner mit derselben Leseoberfläche wie ZipFile."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def namelist(self):
        return [p.relative_to(self.path).as_posix()
                for p in self.path.rglob("*")
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(self.path).parts)]

    def read(self, name):
        return (self.path / name).read_bytes()

    def open_video(self, name):
        import av
        return av.open(str(self.path / name))


def open_source(path):
    path = Path(path)
    return DirSource(path) if path.is_dir() else ZipFile(path)


def parse_hf_repo(spec):
    text = str(spec).strip().rstrip("/")
    prefix = "https://huggingface.co/datasets/"
    if text.startswith(prefix):
        text = text[len(prefix):]
    parts = [p for p in text.split("/") if p]
    if len(parts) == 2 and not Path(spec).suffix:
        return "/".join(parts)
    return None


def download_hf_dataset(repo_id, need_tactile=False, need_head=False):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Für Hugging-Face-Datensätze bitte 'pip install huggingface_hub' installieren.") from exc
    patterns = ["meta/**", "data/**"]
    if need_tactile or need_head:
        patterns.extend(f"videos/observation.images.{key}/**" for key in replay_video.PADS)
    if need_head:
        patterns.append("videos/observation.images.head_left/**")
    print(f"Lade Datensatz {repo_id} von Hugging Face ...", flush=True)
    try:
        return Path(snapshot_download(repo_id=repo_id, repo_type="dataset", allow_patterns=patterns))
    except Exception as exc:
        raise RuntimeError(
            f"Datensatz {repo_id} konnte nicht von Hugging Face geladen werden ({exc}). "
            f"Bei privatem Repo zuerst 'hf auth login' ausführen."
        ) from exc


def resolve_source(source, task, need_tactile=False, need_head=False):
    if source is not None:
        local = Path(source)
        if local.exists():
            return local
        repo_id = parse_hf_repo(source)
        if repo_id:
            return download_hf_dataset(repo_id, need_tactile=need_tactile, need_head=need_head)
        raise FileNotFoundError(f"Quelle nicht gefunden: {source}")
    if DEFAULT_DATA.exists():
        zips = list(DEFAULT_DATA.rglob(f"*{task}*lerobot*.zip"))
        dirs = [p.parents[1] for p in DEFAULT_DATA.rglob("meta/info.json")
                if task in p.parents[1].name.lower()]
        matches = zips + dirs
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Mehrere lokale Treffer unter {DEFAULT_DATA} gefunden, bitte Pfad angeben.")
    if task == "board":
        return download_hf_dataset(HF_BOARD_REPO, need_tactile=need_tactile, need_head=need_head)
    raise FileNotFoundError(
        f"Kein lokales {task}-Dataset unter {DEFAULT_DATA} gefunden. "
        "Bitte ZIP-Pfad, lokalen Ordner oder Hugging-Face-Dataset angeben."
    )


def read_recording(z):
    (meta,) = [p for p in z.namelist() if p.split("/")[-2:] == ["meta", "info.json"]]
    root = meta[:-len("meta/info.json")]
    info = json.loads(z.read(meta))
    if (info.get("robot_type"), info.get("tcp_frame_convention")) != ("xtac_umi_g1", "mirrored-v1"):
        raise ValueError("Erwartet XTac UMI G1 mit TCP-Konvention mirrored-v1")
    names = info["features"]["observation.state"]["names"]
    indices = [[names.index(f"{side}_tcp.{key}") for key in
                ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6")]
               + [names.index(f"{side}_gripper.pos")] for side in SIDES]

    def rows(folder, columns=None):
        for key in sorted(z.namelist()):
            if key.startswith(root + folder + "/") and key.endswith(".parquet"):
                yield from pq.read_table(io.BytesIO(z.read(key)), columns=columns).to_pylist()

    episodes = list(rows("meta/episodes"))
    data = list(rows("data", ["episode_index", "frame_index", "index", "timestamp", "observation.state"]))
    if len(episodes) != info["total_episodes"] or len(data) != info["total_frames"]:
        raise ValueError("Anzahl der Episoden oder Frames stimmt nicht mit info.json überein")
    start = 0
    for n, ep in enumerate(episodes):
        stop = start + ep["length"]
        if (ep["episode_index"], ep["dataset_from_index"], ep["dataset_to_index"]) != (n, start, stop):
            raise ValueError(f"Ungültige Grenzen für Episode {n}")
        for i, row in enumerate(data[start:stop]):
            if ((row["episode_index"], row["frame_index"], row["index"]) != (n, i, start+i)
                    or abs(row["timestamp"] * info["fps"] - i) > .001):
                raise ValueError(f"Fehler bei Episode {n}, Frame {i}")
        start = stop
    state = np.asarray([r["observation.state"] for r in data], dtype=float)[:, indices]
    if (start != len(data) or not np.isfinite(state).all()
            or np.any((state[..., 9] < 0) | (state[..., 9] > 1))):
        raise ValueError("Ungültige Zustände, Öffnungswerte oder Episodenlängen")
    return root, info, episodes, state


def build_model(task=None):
    """Originale Xense Master mit den vorhandenen Aufgaben und Szenen kombinieren."""
    xml = ET.fromstring(umi_sim.build_xml(None))
    world = xml.find("worldbody")
    world.remove(world.find("body[@name='gripper']"))
    world.remove(world.find("body[@name='target']"))
    for tag in ("equality", "contact", "actuator"):
        xml.remove(xml.find(tag))
    # Bei gemessenen Posen sind Kontakte und frei simulierte Kräfte unbestimmt.
    ET.SubElement(xml.find("option"), "flag", contact="disable")
    xml.find("visual/quality").attrib.update(offsamples="2", shadowsize="1024", numslices="24", numstacks="12")
    xml.find("visual/global").attrib.update(offwidth="752", offheight="564")
    world.find("geom[@name='table']").set("size", "0 0 .01")
    xml.find("asset/texture[@name='tbl']").attrib.update(rgb1=".66 .70 .74", rgb2=".61 .65 .69")
    xml.find("asset/material[@name='table']").set("reflectance", "0")
    ET.SubElement(xml, "custom")
    for side in SIDES:
        add_hand(xml, side)
    if task == "magiccube":
        replay_objects.cube_xml(world)
    elif task == "board":
        world.find("geom[@name='table']").set("pos", "0 0 -.68")
        world.find("light[@name='key']").attrib.update(pos="-.6 -.6 1.5", dir=".6 .6 -1")
        replay_objects.board_xml(world)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    return model


def forward(model, data, pose, timestamp, objects=None, k=0):
    data.mocap_pos[:] = pose[:, :3]
    data.mocap_quat[:] = pose[:, 3:]
    data.time = timestamp
    if objects is not None:
        objects.place(model, data, k)
    mujoco.mj_forward(model, data)


def set_camera(camera, tcp, objects):
    if objects.ink is not None:
        camera.azimuth, camera.elevation = 13, -8
        camera.lookat[:] = objects.pos[0, 0] + [-.10, 0, .43]
        camera.distance = 1.29
        return
    camera.azimuth = 0
    camera.elevation = -51
    camera.lookat[:] = (tcp.min(axis=(0, 1)) + tcp.max(axis=(0, 1))) / 2
    camera.lookat[0] -= .06
    camera.distance = .83


def camera_path(tcp, block, fps, objects):
    """Beide Hände im Bild halten, ohne die eigentlichen Bewegungen zu glätten."""
    handles = tcp - .20 * block[:, :, 3:6]
    points = np.concatenate((tcp, handles), axis=1)
    middle = (points.min(axis=1) + points.max(axis=1)) / 2
    radius = np.linalg.norm(points - middle[:, None], axis=-1).max(axis=1)
    path = np.column_stack((middle, np.maximum(.49, 2.15 * radius + .14)))
    if objects.ink is not None:
        center = objects.pos[0, 0] + [-.10, 0, .44]
        eraser = objects.pos[:, 2]
        zoom = np.clip((eraser[:, 2] - objects.pos[0, 0, 2] - .14) / .42, 0, 1)
        path[:, :3] = center + .50 * zoom[:, None] * (eraser - center)
        path[:, 3] = 1.21 - .28 * zoom
    else:
        # Näher an den Würfel, sobald beide Hände zusammenkommen.
        path[:, 3] -= .07 * np.clip((.11 - np.linalg.norm(tcp[:, 0] - tcp[:, 1], axis=1))/.07, 0, 1)
    half = fps // 3
    padded = np.pad(path, ((half, half), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2*half+1, axis=0).mean(axis=-1)


def dashboard(scene, images, title, n, k, length, fps, gap):
    import cv2

    canvas = np.empty((720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (1279, 719), (16, 25, 38), -1)
    white = (241, 246, 251)
    muted = (165, 184, 204)

    def label(x, y, text, size=.55, color=white, thickness=1):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)

    label(24, 39, title, .83, white, 2)
    label(800, 38, f"Episode {n:02d}", .70, white, 2)
    label(1030, 38, f"{k/fps:05.2f} / {length/fps:05.2f} s", .65)
    label(24, 79, "MuJoCo   /   Greifer gemessen, Objektbewegung geschaetzt", .53, muted)
    label(800, 79, "Kopfkamera   /   Original", .56, muted)
    canvas[94:658, 24:776] = scene
    canvas[94:436, 800:1256] = images[0]
    label(800, 469, "Tastsensoren   /   Original", .56, muted)
    for i, pad in enumerate(images[1:]):
        x = 800 + i*114 + (i//2)*4
        canvas[484:548, x:x+110] = pad
    for j, (name, color) in enumerate(zip(("Links", "Rechts"), COLORS)):
        x = 800 + j * 232
        label(x, 579, name, .59, color, 2)
        label(x+139, 579, f"{gap[j]:5.3f}")
        canvas[596:603, x:x+224] = (46, 63, 80)
        canvas[596:603, x:x+round(gap[j]*224)] = color
    label(800, 646, "Greiferposition   /   normiert  0 - 1", .54, muted)
    canvas[687:692, 24:1256] = (46, 63, 80)
    canvas[687:692, 24:24+round((k+1)/length*1232)] = (139, 218, 231)
    return canvas


def render_video(path, archive, root, info, episodes, state, model, data, trajectories, task=None):
    import av
    from contextlib import ExitStack

    path.parent.mkdir(parents=True, exist_ok=True)
    fps = info["fps"]
    title = "XTac UMI   /   " + ("Whiteboard" if (task == "board" or "board" in root.lower()) else "MagicCube")
    camera = mujoco.MjvCamera()
    with ExitStack() as stack:
        z = stack.enter_context(open_source(archive))
        cameras = [("head_left", 456, 342)]
        cameras += [(key, 110, 64) for key in replay_video.PADS]
        sources = [replay_video.VideoTrack(z, root, info, *c) for c in cameras]
        for source in sources:
            stack.callback(source.close)
        renderer = stack.enter_context(mujoco.Renderer(model, 564, 752))
        out = stack.enter_context(av.open(str(path), "w"))
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}
        for ep in episodes:
            n = ep["episode_index"]
            poses, tcp, objects = trajectories[n]
            block = state[ep["dataset_from_index"]:ep["dataset_to_index"]]
            print(f"Rendere Episode {n:02d} ...", flush=True)
            set_camera(camera, tcp, objects)
            for k, cam in enumerate(camera_path(tcp, block, fps, objects)):
                forward(model, data, poses[k], k / fps, objects, k)
                camera.lookat[:] = cam[:3]
                camera.distance = cam[3]
                renderer.update_scene(data, camera=camera, scene_option=umi_sim.SHOW_ALL)
                frame = dashboard(renderer.render(), [s.frame(ep, k) for s in sources], title,
                                  n, k, len(poses), fps, block[k, :, 9])
                out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        out.mux(stream.encode())
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if stream.frames != sum(ep["length"] for ep in episodes) or stream.average_rate != fps:
            raise ValueError("Unerwartete Länge oder Bildrate des Replay-Videos")
    print(path.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?",
                        help="LeRobot-v3-ZIP, lokaler Ordner oder Hugging-Face-Repo (z. B. ma2435/xtac-umi-whiteboard)")
    parser.add_argument("--task", choices=("magiccube", "board"), help="Szene und Auswahl des Datensatzes")
    parser.add_argument("--episode", type=int, help="Nullbasierte Episodennummer, Standard: alle")
    parser.add_argument("--video", type=Path, help="MP4 mit MuJoCo und synchronen Originalbildern")
    parser.add_argument("--viewer", action="store_true", help="Interaktive 3D-Wiedergabe in Endlosschleife")
    parser.add_argument("--check-tactile", action="store_true", help="Alle vier Taktilspuren auf Bildzuordnung prüfen")
    parser.add_argument("--capture", type=Path, help="Ansicht mit Taktilfeld als PNG oder MP4 speichern")
    parser.add_argument("--frame", type=int, default=0, help="Startbild im Viewer oder für --capture")
    args = parser.parse_args()
    if args.video is not None and args.video.suffix.lower() != ".mp4":
        parser.error("--video erwartet eine MP4-Datei.")
    if args.capture and args.capture.suffix.lower() not in (".png", ".mp4"):
        parser.error("--capture erwartet eine PNG- oder MP4-Datei.")
    if args.task:
        task = args.task
    elif args.source:
        task = "board" if "board" in args.source.lower() else "magiccube"
    else:
        task = "board"
    need_tactile = bool(args.viewer or args.capture or args.check_tactile or args.video)
    try:
        archive = resolve_source(args.source, task, need_tactile=need_tactile, need_head=bool(args.video))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    with open_source(archive) as z:
        root, info, episodes, state = read_recording(z)
    if args.episode is not None:
        if not 0 <= args.episode < len(episodes):
            parser.error(f"Episode muss zwischen 0 und {len(episodes)-1} liegen.")
        episodes = [episodes[args.episode]]
    fps = info["fps"]
    if not 0 <= args.frame < episodes[0]["length"]:
        parser.error("Startbild liegt außerhalb der Episode.")
    model = build_model(task)
    contacts = replay_objects.contact_ranges(task, total_episodes=info["total_episodes"])
    motion = replay_objects.board_motion if task == "board" else replay_objects.cube_motion
    data = mujoco.MjData(model)
    trajectories = {}
    sites = [model.site(side + "_tcp").id for side in SIDES]
    for ep in episodes:
        n = ep["episode_index"]
        block = state[ep["dataset_from_index"]:ep["dataset_to_index"]]
        poses, tcp = make_trajectory(model, block)
        objects = motion(model, block, tcp, contacts, n)
        trajectories[n] = poses, tcp, objects
        for k, pose in enumerate(poses):
            forward(model, data, pose, k / fps, objects, k)
            if not np.isfinite(data.xpos).all() or not np.isfinite(data.xquat).all():
                raise ValueError(f"Ungültige Objektpose in Episode {n}, Frame {k}")
            if not np.allclose(data.site_xpos[sites], tcp[k], atol=1e-8, rtol=0):
                raise ValueError(f"TCP-Abweichung in Episode {n}, Frame {k}")
        note = "" if objects.ink is None else f"   Striche entfernt: {(~objects.ink[-1]).sum()}/{len(objects.ink[-1])}"
        print(f"Episode {n:02d}  {len(poses):4d} Frames  {len(poses)/fps:5.2f} s   Griff {objects.start}-{objects.stop}{note}")
    count = sum(ep["length"] for ep in episodes)
    print(f"MuJoCo {mujoco.__version__} | {len(episodes)} Episoden | {count} Frames | {fps} Hz", flush=True)
    if args.check_tactile:
        from contextlib import closing
        with open_source(archive) as z, closing(replay_video.TactileImages(z, root, info)) as images:
            for ep in episodes:
                mid = ep["length"] // 2
                for k in range(ep["length"]):
                    frames = images.read(ep, k)
                    if k == mid:
                        reference = frames
                # Rücksprung und Pause müssen dasselbe Sensorbild wie das Abspielen liefern.
                for k in (mid, mid):
                    if not all(np.array_equal(img, ref) for img, ref in zip(images.read(ep, k), reference)):
                        raise ValueError(f"Taktilbild weicht ab, Episode {ep['episode_index']}, Bild {k}")
                print(f"Taktil geprüft: Episode {ep['episode_index']:02d}", flush=True)
        print(f"{count * 4} Sensorbilder mit passendem Zeitstempel", flush=True)
    if args.video:
        render_video(args.video, archive, root, info, episodes, state, model, data, trajectories, task=task)
    if args.viewer or args.capture:
        if __package__:
            from .replay_viewer import view
        else:
            from replay_viewer import view
        with open_source(archive) as z:
            view(model, data, trajectories, episodes, z, root, info, set_camera, forward,
                 args.capture, args.frame, task=task)


if __name__ == "__main__":
    main()
