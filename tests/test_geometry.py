"""Small deterministic geometry regressions, independent of model weights and video data."""

import unittest

import cv2
import numpy as np

from rally3d.geometry import Camera, CalibrationError, calibrate, reconstruct
from rally3d.geometry.camera import HALF_LENGTH, HALF_WIDTH, WORLD_CORNERS


def reference_camera(centre=(2.8, -7.9, 2.1)):
    width, height = 1280, 720
    centre = np.array(centre, dtype=float)
    forward = -centre / np.linalg.norm(centre)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    k = np.array([[1920.0, 0, width / 2], [0, 1920.0, height / 2], [0, 0, 1.0]])
    camera = Camera(width, height, k, rotation, -rotation @ centre, np.empty((4, 2)), "test", 0.0)
    camera.corners = camera.project(WORLD_CORNERS)
    return camera


def observed_bounce(camera):
    # Independent closed-form reference with linear drag; horizontal velocity
    # loses six percent at bounce, while normal restitution is 0.85.
    times = np.arange(13) * 0.04
    tb = 0.305
    dt = times - tb
    distance = (1 - np.exp(-1.05 * dt)) / 1.05
    velocities = np.where((dt < 0)[:, None], [0.5, -5.2, -2.2], [0.47, -4.888, 1.87])
    anchor = np.array([0.02, -0.72, 0.020])
    world = anchor + distance[:, None] * velocities
    world[:, 2] += -9.81 * (dt - distance) / 1.05
    pixels = camera.project(world)
    obs = [
        dict(frame=i, t=t, u=u, v=v, confidence=1.0)
        for i, (t, (u, v)) in enumerate(zip(times, pixels))
    ]
    u, v = camera.project(anchor)
    return obs, [dict(frame=8, t=tb, u=u, v=v)], world


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.camera = reference_camera()
        self.frame = np.zeros((self.camera.height, self.camera.width, 3), np.uint8)

    def test_manual_round_trip_and_order(self):
        cam = calibrate([self.frame], corners=self.camera.corners)
        point = np.array([0.4, -0.59, 0.27])
        np.testing.assert_allclose(
            cam.intersect(self.camera.project(point), z=point[2]), point, atol=0.004
        )
        with self.assertRaises(CalibrationError):
            calibrate([self.frame], corners=self.camera.corners[::-1])

    def test_auto_corner_order_uses_net_and_dimensions(self):
        self.check_auto_corners(self.camera)

    def test_low_oblique_angle_with_intermittent_occlusion(self):
        self.check_auto_corners(reference_camera((6.2, -6., 1.05)), occlude=True)

    def check_auto_corners(self, camera, occlude=False):
        image = self.frame.copy()
        image[:] = (45, 55, 140)
        quad = camera.corners.round().astype(np.int32)
        cv2.fillConvexPoly(image, quad, (110, 60, 40))
        cv2.polylines(image, [quad], True, (230, 230, 230), 2)
        for ends in [
            ([0, -HALF_LENGTH, 0], [0, HALF_LENGTH, 0]),
            ([-HALF_WIDTH - 0.15, 0, 0.1525], [HALF_WIDTH + 0.15, 0, 0.1525]),
        ]:
            a, b = camera.project(ends).round().astype(int)
            cv2.line(image, a, b, (225, 225, 225), 2)
        box = np.r_[quad.min(axis=0), quad.max(axis=0)]
        frames = [image]
        if occlude:
            frames = [image.copy() for _ in range(5)]
            for i, frame in enumerate(frames):
                x = box[0] + i*(box[2]-box[0])//4
                frame[:, x-35:x+35] = (71, 36, 220)
        cam = calibrate(frames, table_box=box)
        self.assertLess(np.max(np.linalg.norm(cam.corners - quad, axis=1)), 11.0)

    def test_featureless_frame_does_not_create_a_table(self):
        with self.assertRaises(CalibrationError):
            calibrate([self.frame], table_box=[100, 300, 900, 400])

    def test_contact_anchor_and_missing_observations(self):
        rows, events, world = observed_bounce(self.camera)
        rows[3].update(u=None, v=None)
        fit = reconstruct(self.camera, rows, events)
        self.assertEqual(len(fit["segments"]), 1)
        self.assertGreaterEqual(len(fit["samples"]), 10)
        for p in fit["samples"]:
            np.testing.assert_allclose([p["x"], p["y"], p["z"]], world[p["frame"]], atol=0.025)
        self.assertIsNone(next(p for p in fit["samples"] if p["frame"] == 3)["reprojection_px"])
        self.assertEqual(reconstruct(self.camera, rows)["samples"], [])
        for i in [3, 4, 5]:
            rows[i].update(u=None, v=None)
        self.assertTrue(
            all(p["frame"] > 5 for p in reconstruct(self.camera, rows, events)["samples"])
        )


if __name__ == "__main__":
    unittest.main()
