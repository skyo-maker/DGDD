"""Viewing aids must respect the evidence, camera cuts, PTS and missing data."""
from copy import deepcopy
import gzip
import json
import tempfile
import unittest

from rally3d.library import Library
from rally3d.watch import analyze_watch, measure_flight


def sample(i, time, y, **changes):
    return dict(frame=i, t=time, x=0., y=y, z=.25, segment="0-0", shot=0) | changes


def clip(n, contacts):
    return dict(samples=[dict(frame=i, shot=0, t=i/25, phase="rally") for i in range(n)],
                events=[dict(frame=i, type="bounce") for i in contacts], segments=[])


class WatchTests(unittest.TestCase):
    def test_speed_weights_intervals_by_pts_without_recording_net_crossings(self):
        rows = [sample(0, 0, -.25), sample(1, .03, -.1), sample(2, .11, .3)]
        estimate = measure_flight(rows)
        self.assertAlmostEqual(estimate["speed_kmh"], 18.)
        self.assertNotIn("net", estimate)
        rows[1]["y"] = -.15
        self.assertAlmostEqual(measure_flight(rows)["speed_kmh"], 18.)

    def test_saved_v1_net_records_disappear_without_overwriting_source(self):
        data = clip(3, [1])
        data["presentation_version"] = 1
        data["samples"] = [sample(0, 0, .3), sample(1, .04, 0.), sample(2, .08, -.2)]
        data["segments"] = [dict(id="0-0", shot=0, start_frame=0, end_frame=2,
                                 contact_frame=1, quality="anchored")]
        data["watch"] = analyze_watch(data)
        data["watch"]["version"] = 1
        data["watch"]["flights"][0]["net"] = dict(height_cm=25., clearance_cm=7.75)
        with tempfile.TemporaryDirectory() as folder:
            lib = Library(folder)
            path = lib.directory / "old.json.gz"
            original = gzip.compress(json.dumps(dict(replay=data)).encode())
            path.write_bytes(original)
            watch = lib.load("old")["replay"]["watch"]
            self.assertEqual(watch["rallies"], data["watch"]["rallies"])
            self.assertAlmostEqual(watch["flights"][0]["speed_kmh"], 22.5)
            self.assertNotIn("net", watch["flights"][0])
            self.assertEqual(path.read_bytes(), original)

    def test_no_cross_segment_or_display_speed(self):
        a, b = sample(0, 0., -.25), sample(1, .05, .1)
        for change in [dict(shot=1), dict(segment="0-1"), dict(frame=3), dict(t=0), dict(t=.5),
                       dict(x=None, display=dict(x=0, y=.1, z=.2)), dict(z=float("nan"))]:
            with self.subTest(change=change):
                self.assertEqual(measure_flight([a, b | change]), dict(speed_kmh=None))
        data = clip(3, [1])
        data["samples"] = [a, b, sample(2, .09, .2, segment="0-1")]
        data["segments"] = [dict(id="0-0", shot=0, start_frame=0, end_frame=2,
                                 contact_frame=1, quality="sensitive")]
        original = deepcopy(data)
        flight, = analyze_watch(data)["flights"]
        self.assertAlmostEqual(flight["speed_kmh"], 25.2)
        self.assertEqual(flight["quality"], "sensitive")
        self.assertEqual(data, original)

    def test_grouping_splits_on_cuts_stoppage_and_pts_but_not_brief_occlusion(self):
        data = clip(230, [1, 18, 50, 84, 85, 140, 160, 161, 229])
        data["samples"][9]["phase"] = "lost"
        data["samples"][70]["phase"] = "ended"
        for row in data["samples"][85:]:
            row["shot"] = 1
        for row in data["samples"][161:]:
            row["t"] += .5
        groups = analyze_watch(data)["rallies"]
        members = [[e["frame"] for e in data["events"] if r["start_frame"] <= e["frame"] <= r["end_frame"]]
                   for r in groups]
        self.assertEqual(members, [[1, 18, 50], [84], [85], [140, 160], [161], [229]])
        self.assertEqual(groups[0]["start_frame"], 0)
        self.assertEqual(groups[-1]["end_frame"], 229)
        self.assertTrue(all(a["end_frame"] < b["start_frame"] for a,b in zip(groups,groups[1:])))
        self.assertEqual(groups[1]["end_frame"], 84)
        self.assertEqual(groups[4]["start_frame"], 161)
        self.assertEqual(analyze_watch(clip(100, []))["rallies"], [])
