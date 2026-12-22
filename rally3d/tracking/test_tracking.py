"""Regression checks for frame attribution, trajectory breaks and subframe time."""

import unittest
from unittest.mock import patch

import numpy as np

from .ball import BallTracker, Vote, _select
from .events import detect_bounces


class TrackingTests(unittest.TestCase):
    def test_real_window_alignment_and_flush(self):
        # A fake network returns the frame number encoded in each input channel.
        class Windows:
            def __init__(self, *_):
                self.frames = [0, 0, 0]

            def build_input(self, image):
                self.frames = self.frames[1:] + [int(image[0, 0, 0])]
                return self.frames

            def build_flush_input(self):
                self.frames = self.frames[1:] + self.frames[-1:]
                return self.frames

            def infer_candidates(self, windows):
                return [[(float(i * 30), 400., .95, 2.)] for i in windows]

        with patch("rally3d.tracking.ball.Model") as model, patch("rally3d.tracking.ball.BallDetector", Windows):
            tracker = BallTracker()
            for length in (0, 1, 2, 8):
                for i in range(length):
                    tracker.add(np.full((108, 192, 3), 10 + i, np.uint8))
                output = tracker.finish(np.arange(length) / 25)
                self.assertEqual(len(output), length)
                for i, p in enumerate(output):
                    self.assertAlmostEqual(p["x"], 3 * (10 + i))
                    self.assertEqual(p["windows"], 3)
                tracker.reset_shot()
                self.assertEqual(tracker.detector.frames, [0, 0, 0])
            model.assert_called_once()

    def test_isolated_outlier_requires_observation_to_replace(self):
        def at(x):
            return Vote(x, 90., .9, 3., 3)

        times = np.arange(5) / 25
        opts = [[at(x)] for x in (10., 20., 800., 40., 50.)]
        self.assertIsNone(_select(opts, times)[2])
        opts[2].append(at(31.))
        self.assertEqual(_select(opts, times)[2].x, 31.)
        # Distractor persists for two high-confidence frames before the ball
        # reappears at the other endpoint (seen at a real racket contact).
        opts = [[at(x)] for x in (240., 220., 900., 905., 230., 250.)]
        self.assertEqual(_select(opts, np.arange(6) / 30)[2:4], [None, None])

    def test_contact_at_variable_rates(self):
        for fps in (24, 25, 30, 50, 60, 120):
            for jitter in (0., .002):
                times = np.arange(2 * fps) / fps
                times += jitter * np.sin(times * 25)
                t = (times - .732) / .04
                points = [{"x": x, "y": y, "confidence": .9} for x, y in zip(
                    200 + 14*t, 500 + 7*t - 25*np.maximum(t, 0) + .6*t**2)]
                corners = [[0, 0], [700, 0], [700, 900], [0, 900]]
                events = detect_bounces(points, times, 1920, 1080, corners)
                self.assertEqual(len(events), 1)
                self.assertLess(abs(events[0]["time"] - .732), .006)
                self.assertLess(abs(events[0]["y"] - 500), 1.)
                self.assertEqual(events[0]["frame"], np.searchsorted(times, events[0]["time"] - 1e-8))
                self.assertEqual(detect_bounces(points, times, 1920, 1080,
                                                [[0, 0], [70, 0], [70, 90], [0, 90]]), [])


if __name__ == "__main__":
    unittest.main()
