"""Kinematische Tests ohne Aufnahme, Videocodecs oder Fenster."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sim import replay_xtac as replay
from sim import replay_objects, umi_sim
from sim.xtac_model import MASTER
from sim.replay_viewer import Playback
import mujoco


def sample():
    # Greifer zeigen aufeinander. Die beiden Fingerpaare öffnen entlang Welt-X.
    state = np.array([[[.3, .10, -.5, 0, -1, 0, -1, 0, 0, 0],
                       [.3, -.1, -.5, 0,  1, 0, -1, 0, 0, 1]]], dtype=float)
    other = state.copy()
    other[0, 0, :3] += [.03, -.08, .05]
    other[0, 1, 9] = .34
    return np.concatenate([state, other])


class ReplayTest(unittest.TestCase):
    def test_cube_layer(self):
        model = replay.build_model("magiccube")
        state = np.repeat(sample()[:1], 32, axis=0)
        state[:, :, 1] = [.006, -.006]
        state[:, :, 9] = .34
        state[5:25, :, 2] += .3
        roll = np.linspace(0, np.pi/2, 10)
        state[8:18, 0, 6] = -np.cos(roll)
        state[8:18, 0, 8] = np.sin(roll)
        _, tcp = replay.make_trajectory(model, state)
        contacts = {(0, "right"): [(3, 26)], (0, "left"): [(8, 17)]}
        obj = replay_objects.cube_motion(model, state, tcp, contacts, 0)
        self.assertGreater(obj.pos[12, 0, 2] - obj.pos[0, 0, 2], .25)
        np.testing.assert_allclose(obj.pos[:, 0], obj.pos[:, 1])
        self.assertAlmostEqual(abs(obj.quat[0, 0] @ obj.quat[0, 1]), 1)
        self.assertAlmostEqual(abs(obj.quat[-1, 0] @ obj.quat[-1, 1]), np.sqrt(.5))
        self.assertAlmostEqual(obj.pos[-1, 0, 2], .0264)

    def test_writing_is_reset_when_rewinding(self):
        model = replay.build_model("board")
        data = mujoco.MjData(model)
        state = np.repeat(sample()[:1], 65, axis=0)
        state[:, 1, 3:9] = [1, 0, 0, 0, 1, 0]
        state[:, 1, 9] = .33
        state[5:60, 1, 2] += .6
        state[5:60, 1, 1] = np.linspace(-.21, .21, 55)
        poses, tcp = replay.make_trajectory(model, state)
        obj = replay_objects.board_motion(model, state, tcp, {}, 0)
        self.assertTrue(obj.ink[0].all())
        self.assertTrue((obj.ink[1:] <= obj.ink[:-1]).all())
        self.assertTrue(0 < obj.ink[33].sum() < obj.ink.shape[1])
        for k, alpha in ((64, 0), (0, 1)):
            replay.forward(model, data, poses[k], k/30, obj, k)
            self.assertTrue(np.all(model.site_rgba[obj.ink_ids, 3] == alpha))

    def test_both_hands(self):
        model = replay.build_model()
        data = mujoco.MjData(model)
        state = sample()
        poses, tcp = replay.make_trajectory(model, state)
        translation = state[0, 0, :3] - tcp[0, 0]
        np.testing.assert_allclose(tcp + translation, state[..., :3])
        for k, pose in enumerate(poses):
            replay.forward(model, data, pose, k / 30)
            for j, side in enumerate(replay.SIDES):
                rotation = data.body(side + "_base_link").xmat.reshape(3, 3)
                self.assertAlmostEqual(np.linalg.det(rotation), 1)
                np.testing.assert_allclose(rotation[:, 2], state[k, j, 3:6], atol=1e-12)
                np.testing.assert_allclose(rotation[:, 0], [0, 0, -1], atol=1e-12)
                np.testing.assert_allclose(data.site(side+"_tcp").xpos, tcp[k, j], atol=1e-12)
                for finger, sign in (("left", -1), ("right", 1)):
                    name = f"{side}_{finger}_link"
                    local = rotation.T @ data.body(name).xmat.reshape(3, 3)
                    angle = np.arctan2(local[2, 1], local[1, 1])
                    self.assertAlmostEqual(angle, sign*.5047492196767601*state[k, j, 9])
                    hinge = rotation.T @ (data.body(name).xpos - data.body(side+"_base_link").xpos)
                    np.testing.assert_allclose(hinge, model.body(name).pos, atol=1e-12)

    def test_vendor_meshes(self):
        config = json.loads((MASTER/"config/master.json").read_text(encoding="utf-8"))
        files = list((MASTER/"meshes").glob("*/*.STL"))
        self.assertEqual(len(files), 34)
        for file in files:
            name = file.relative_to(MASTER/"meshes").as_posix()
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), config["mesh_sha256"][name])

    def test_playback_clock(self):
        stream = Playback([{"length": 30}, {"length": 80}], 30)
        stream.advance(5.)
        stream.advance(5.4)
        self.assertEqual(stream.k, 12)
        stream.seek(8)
        stream.advance(20.)
        self.assertEqual(stream.k, 8)
        stream.paused = False
        stream.advance(21.)
        self.assertEqual(stream.k, 8)
        stream.advance(22.)
        self.assertEqual((stream.index, stream.k), (1, 0))
        stream.switch(-1)
        self.assertEqual((stream.index, stream.k), (0, 0))

    def test_degenerate_rotation(self):
        bad = sample()
        bad[0, 0, 6:9] = bad[0, 0, 3:6]
        with self.assertRaises(ValueError):
            replay.rotations(bad)

    def test_original_experiment(self):
        episode = umi_sim.run_episode(0, "tactile", False, render=False)
        self.assertGreater(len(episode["obj_z"]), 0)
        self.assertTrue(np.isfinite(episode["tactile_force"]).all())

    def test_parse_hf_repo(self):
        self.assertEqual(replay.parse_hf_repo("ma2435/xtac-umi-whiteboard"), "ma2435/xtac-umi-whiteboard")
        self.assertEqual(
            replay.parse_hf_repo("https://huggingface.co/datasets/ma2435/xtac-umi-whiteboard/"),
            "ma2435/xtac-umi-whiteboard",
        )
        self.assertIsNone(replay.parse_hf_repo("Data/board.zip"))

    def test_dir_source_read_recording(self):
        state = sample()
        names = [f"{s}_tcp.{k}" for s in replay.SIDES for k in ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6")]
        names += [f"{s}_gripper.pos" for s in replay.SIDES]
        rows = [
            np.concatenate([state[k, 0, :9], state[k, 1, :9], [state[k, 0, 9], state[k, 1, 9]]]).tolist()
            for k in range(len(state))
        ]
        info = {
            "robot_type": "xtac_umi_g1",
            "tcp_frame_convention": "mirrored-v1",
            "fps": 30,
            "total_episodes": 1,
            "total_frames": len(state),
            "features": {"observation.state": {"names": names}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
            (base / "data" / "chunk-000").mkdir(parents=True)
            (base / ".git").mkdir()
            (base / ".git" / "HEAD").write_text("ref: refs/heads/main", encoding="utf-8")
            (base / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
            pq.write_table(pa.table({
                "episode_index": [0],
                "length": [len(state)],
                "dataset_from_index": [0],
                "dataset_to_index": [len(state)],
            }), base / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
            pq.write_table(pa.table({
                "episode_index": [0, 0],
                "frame_index": [0, 1],
                "index": [0, 1],
                "timestamp": [0.0, 1 / 30],
                "observation.state": rows,
            }), base / "data" / "chunk-000" / "file-000.parquet")
            with replay.open_source(base) as src:
                root, loaded_info, episodes, loaded_state = replay.read_recording(src)
            self.assertEqual(root, "")
            self.assertEqual(loaded_info["total_episodes"], 1)
            self.assertEqual(len(episodes), 1)
            np.testing.assert_allclose(loaded_state, state)


if __name__ == "__main__":
    unittest.main()
