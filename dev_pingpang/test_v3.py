"""Regression tests with known physical events, independent of public video IDs/GT."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'participant/pingpang'))
from core.types import Landing, RunContext, VideoMeta
from participant.event_logic import BallPoint, Contact, _select_contacts, infer_events, sanitize_events
from participant.shot_boundary import ShotBoundaryDetector
from participant.solution import Solution


def arc(t):
    return 840 + 14*t, 450 + 24*t - 40*max(0., t) + t*t


class Events(unittest.TestCase):
    def test_missing_observation_spike_and_frame_rate(self):
        for fps in (25, 50):
            n = fps * 16 // 25
            pts = []
            for f in range(n):
                t = f*25/fps - 7
                if t == -1:
                    continue
                x, y = arc(t)
                pts.append(BallPoint(f, x + (350 if t == 5 else 0), y, .96))
            events = infer_events(pts, 1920, 1080, n, fps=fps)
            self.assertEqual(len(events), 1)
            ev = events[0]
            self.assertLessEqual(abs(ev.frame_id - 7*fps/25), 1)
            self.assertLess(np.hypot(ev.x-840, ev.y-450), 15)

    def test_same_half_requires_evidence(self):
        a = Contact(5, 810, 440, 10, 0)
        for half, track, expected in [(0, np.arange(14), 1), (1, np.arange(14), 2),
                                      (None, np.arange(14), 2), (0, np.array([5, 12]), 2)]:
            b = Contact(12, 820, 445, 9, half)
            self.assertEqual(len(_select_contacts([a, b], track, True)), expected)
            self.assertEqual(len(_select_contacts([a, b], track, False)), 2)

    def test_bounds_and_priority(self):
        candidates = [Landing(1, 319., 239.), Landing(2, 320., 240.),
                      Landing(9, 10., 10.), Landing(0, np.nan, 10.)]
        kept = sanitize_events(candidates, 320, 240, 3, [1, 2, 10, 10])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].frame_id, 2)
        self.assertTrue(319.99 < kept[0].x < 320 and 239.99 < kept[0].y < 240)

    def test_near_black_uint8_is_not_normalized_float(self):
        cut = ShotBoundaryDetector()
        self.assertFalse(cut.update(np.zeros((540, 960, 3), np.uint8)))
        self.assertFalse(cut.update(np.ones((540, 960, 3), np.uint8)))
        self.assertTrue(cut.update(np.full((540, 960, 3), 245, np.uint8)))

    def test_cut_equals_two_independent_shots(self):
        # The fake network decodes the visible white ball, and records each
        # triplet's background, so a cross-shot network input cannot go unnoticed.
        triplets, table_backgrounds = [], []

        class Ball:
            def infer(self, tensor):
                red = tensor[:, ::3]
                triplets.append(red[0, :, 0, 0].copy())
                return (red > 2.).astype(np.float32)

        class Table:
            def infer(self, tensor):
                table_backgrounds.append(tensor[0, 0, 0, 0])
                return np.full((1, 1, 48, 80), -8.)

        def play(sol, frames):
            meta = VideoMeta('fixture', '', '', 25, 512, 288, len(frames))
            sol.reset(meta)
            for i, frame in enumerate(frames):
                sol.process_frame(frame, {'frame_id': i})
            return sol.finish_video(meta)

        def shot(bg):
            frames = []
            for f in range(17):
                image = np.full((288, 512, 3), bg, dtype=np.uint8)
                x, y = arc(f-8)
                image[round(y*288/1080), round(x*512/1920)] = 255
                frames.append(image)
            return frames

        with patch('core.trt.load_or_build', side_effect=[(Ball(), 'fixture'), (Table(), 'fixture')]):
            sol = Solution()
            sol.prepare(RunContext('', '', 'cpu'))
        try:
            a, b = shot(20), shot(170)
            separate = play(sol, a) + [Landing(e.frame_id+len(a), e.x, e.y) for e in play(sol, b)]
            triplets.clear()
            table_backgrounds.clear()
            together = play(sol, a+b)
            self.assertEqual([e.frame_id for e in together], [8, 25])
            self.assertEqual(together, separate)
            self.assertTrue(all(np.ptp(triplet) == 0 for triplet in triplets))
            np.testing.assert_allclose(table_backgrounds, np.array([20, 170])/255.)
        finally:
            sol.worker.shutdown()


if __name__ == '__main__':
    unittest.main()
