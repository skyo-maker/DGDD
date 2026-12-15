"""Regressions for the viewing track, independent of the detector weights."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from rally3d.runtime import use_local_runtime

use_local_runtime()
from rally3d.geometry.camera import Camera, WORLD_CORNERS
from rally3d.geometry.presentation import present_ball
from rally3d.library import as_json
from rally3d.pipeline import add_presentation, apply_edits, upgrade_replay
from rally3d.players import present_players


def side_camera():
    centre = np.array([8., 0., 3.])
    forward = -centre / np.linalg.norm(centre)
    right = np.array([0., 1., 0.])
    rotation = np.stack([right, np.cross(forward, right), forward])
    k = np.array([[1400., 0., 640], [0., 1400., 360], [0., 0., 1.]])
    cam = Camera(1280, 720, k, rotation, -rotation @ centre, None, "manual", 0.)
    cam.corners = cam.project(WORLD_CORNERS)
    return cam


class PresentationTest(unittest.TestCase):
    def setUp(self):
        self.cam = side_camera()

    def samples(self, count=28, warp=False):
        samples = []
        for i in range(count):
            x, y, z = .10, 1.85 - .22*abs(i-12), .23
            u, v = self.cam.project([x, y, z])
            dx = 3*i if warp else 0
            samples.append(dict(frame=i, t=i*.04 + .001*np.sin(i), u=u+dx, v=v, confidence=.95,
                                source="detector", quality="unavailable", segment=None, shot=0,
                                reference_to_image=[[1., 0., dx], [0., 1., 0.]],
                                x=None, y=None, z=None, players=[]))
        return samples

    def test_ray_only_short_gap_and_registration(self):
        tracks = []
        for warped in (False, True):
            samples = self.samples(warp=warped)
            for i in [6, 7, 8]:
                samples[i].update(u=None, v=None, confidence=0., source="missing")
            original = deepcopy(samples)
            present_ball(samples, self.cam, [])
            self.assertTrue(all(s["display"] is not None for s in samples))
            self.assertEqual(samples[7]["display"]["kind"], "bridge")
            self.assertEqual(samples[10]["display"]["kind"], "projected")
            self.assertEqual(len({s["display"]["run"] for s in samples}), 1)
            self.assertTrue(all(s["display"]["z"] >= .02 for s in samples))
            self.assertEqual(original, [{k: s[k] for k in original[0]} for s in samples])
            tracks.append([s["display"] for s in samples])
            as_json(samples)
        self.assertEqual(*tracks)

    def test_unrelated_fit_depths_join_without_erasing_a_return(self):
        samples = self.samples()
        for i, s in enumerate(samples):
            s.update(x=-.45 if i < 12 else .55, y=1.85-.22*abs(i-12), z=.23,
                     segment="a" if i < 12 else "b", quality="sensitive")
        present_ball(samples, self.cam, [])
        track = np.array([[s["display"][k] for k in "xyz"] for s in samples])
        self.assertLess(np.max(np.linalg.norm(np.diff(track, axis=0), axis=1)), .4)
        self.assertGreater(track[12, 1], 1.5)
        self.assertGreater(track[12, 1], track[9, 1])
        self.assertGreater(track[12, 1], track[15, 1])
        self.assertEqual(samples[11]["display"]["run"], samples[12]["display"]["run"])
        self.assertEqual(samples[11]["x"], -.45)

    def test_idle_lost_end_and_long_gap(self):
        samples = self.samples(40)
        for i, s in enumerate(samples):
            if i < 4 or 12 <= i <= 25 or i > 33:
                s.update(u=None, v=None, source="missing")
        present_ball(samples, self.cam, [])
        self.assertEqual(samples[0]["phase"], "waiting")
        self.assertEqual(samples[12]["phase"], "lost")
        self.assertEqual(samples[24]["phase"], "ended")
        self.assertFalse(any(s["display"] for s in samples[12:26]))
        self.assertNotEqual(samples[10]["display"]["run"], samples[26]["display"]["run"])
        for s in samples:
            s.update(u=500., v=350.)
        present_ball(samples, self.cam, [])
        self.assertTrue(all(s["phase"] == "waiting" and not s["display"] for s in samples))
        present_ball(samples, None, [])
        self.assertTrue(all(s["phase"] == "uncalibrated" and not s["display"] for s in samples))

    def test_cut_and_pts_discontinuity(self):
        samples = self.samples()
        for i, s in enumerate(samples):
            if i >= 10:
                s["shot"] = 1
            if i >= 18:
                s["t"] += .5
        for i in [9, 10]:
            samples[i].update(u=None, v=None)
        replay = dict(samples=samples, shots=[dict(start=i, camera=self.cam.to_dict()) for i in [0, 10]],
                      events=[])
        add_presentation(replay, [])
        self.assertIsNone(samples[9]["display"])
        self.assertIsNone(samples[10]["display"])
        self.assertNotEqual(samples[17]["display"]["run"], samples[18]["display"]["run"])

    def test_do_not_join_unrelated_detections_near_an_edge(self):
        for shift_time in (False, True):
            samples = self.samples(20)
            for i, s in enumerate(samples):
                if 5 <= i < 12:
                    s.update(u=None, v=None, confidence=0., source="missing")
                else:
                    # Runs either move in the same direction, or return
                    # after an actual timestamp discontinuity.
                    step = (4-i) if i < 5 else ((i-12) if shift_time else (12-i))
                    s.update(u=100.+step*25., v=380.)
                if shift_time and i >= 10:
                    s["t"] += .35
            present_ball(samples, self.cam, [])
            self.assertIsNotNone(samples[4]["display"])
            self.assertFalse(any(s["display"] for s in samples[5:12]))
            self.assertNotEqual(samples[4]["display"]["run"], samples[12]["display"]["run"])

    def test_stationary_distractor_and_spurious_peak(self):
        samples = self.samples()
        samples[10].update(u=50., v=40.)
        present_ball(samples, self.cam, [])
        self.assertEqual(samples[10]["display"]["kind"], "bridge")
        self.assertEqual(samples[10]["u"], 50.)
        for i, s in enumerate(samples):
            s.update(u=500. if i < 15 else 750., v=350.)
        present_ball(samples, self.cam, [])
        self.assertFalse(any(s["display"] for s in samples))

    def test_cropped_torso_and_short_gap_do_not_create_legs(self):
        samples = self.samples(8)
        rows = []
        for i, s in enumerate(samples):
            raw = []
            if i != 3:
                joints, relative = [None]*33, [None]*33
                hip = np.array([0., 2., .085])
                for k, delta in [(0, [0, 0, .65]), (11, [-.18, 0, .45]), (12, [.18, 0, .45]),
                                 (23, [-.1, 0, 0]), (24, [.1, 0, 0])]:
                    joints[k] = self.cam.project(hip+delta).tolist()
                    relative[k] = (self.cam.R @ delta).tolist()
                identifier = 3 if i < 3 else 8
                s["players"] = [dict(id=identifier, box=[920, 230, 1050, 390], joints2d=joints,
                                     position=None, joints3d=[None]*33)]
                raw = [dict(id=identifier, relative3d=relative)]
            rows.append(dict(people=raw, warp=s["reference_to_image"]))
        present_players(samples, rows, self.cam)
        people = [s["display_players"][0] for s in samples]
        self.assertEqual(people[3]["source"], "interpolated")
        self.assertEqual(people[4]["source"], "torso")
        self.assertTrue(all(p["joints3d"][11] and p["joints3d"][27] is None for p in people))
        self.assertFalse(samples[3]["players"])
        self.assertIsNone(samples[0]["players"][0]["position"])

    def test_recalibration_respects_selected_shot(self):
        state = dict(width=1280, height=720, source={}, frames=[dict(shot=i//5) for i in range(10)],
                     shots=[dict(start=0, camera={"source": "manual"}), dict(start=5, error="failed")])
        with patch("rally3d.pipeline.check_source", return_value="clip"), \
             patch("rally3d.pipeline._calibrate_shot", return_value=self.cam) as fit:
            apply_edits(state, auto_corner_frame=6)
            fit.assert_called_once_with("clip", state["frames"], 5, 10, focus=6)
            self.assertEqual(state["shots"][0]["camera"], {"source": "manual"})
            self.assertNotIn("error", state["shots"][1])
            with self.assertRaises(ValueError):
                apply_edits(state, auto_corner_frame=-1)
            with self.assertRaises(ValueError):
                apply_edits(state, self.cam.corners, auto_corner_frame=6)

    def test_missing_source_keeps_old_uncalibrated_pixels_available(self):
        samples = self.samples()
        original = deepcopy(samples)
        state = dict(source={"path": "missing.mp4"}, frames=[{} for _ in samples])
        replay = dict(samples=samples, shots=[dict(start=0, camera=None)], events=[])
        with patch("rally3d.pipeline.check_source", side_effect=ValueError("missing")), \
             patch("rally3d.pipeline.solve") as refit:
            upgrade_replay(state, replay)
            refit.assert_not_called()
        self.assertEqual(replay["presentation_version"], 1)
        self.assertTrue(all(s["phase"] == "uncalibrated" and s["display"] is None for s in samples))
        self.assertEqual(original, [{k: s[k] for k in original[0]} for s in samples])


if __name__ == "__main__":
    unittest.main()
