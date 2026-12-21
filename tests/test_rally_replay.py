"""Exercise the exported demo through the same HTTP interface as the browser."""
import gzip
from http.client import HTTPConnection
import json
from math import dist, isfinite
from pathlib import Path
import tempfile
from threading import Thread
import time
import unittest

from rally3d.runtime import PACKAGE, use_local_runtime

use_local_runtime()
import av

from rally3d.service import make_server
from rally3d.library import Library
from rally3d.video import check_source


@unittest.skipUnless((PACKAGE/"examples/wtt-side.json.gz").is_file(), "packaged match required")
class ReplayServiceTest(unittest.TestCase):
    @unittest.skipUnless((PACKAGE/"examples/wtt-houston.json.gz").is_file(), "Houston match required")
    def test_old_match_keeps_evidence_and_bridges_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Library(directory)
            path = library.find("wtt-houston")
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                original = json.load(stream)["replay"]
            replay = library.load("wtt-houston")["replay"]
        self.assertEqual(replay["events"], original["events"])
        samples = replay["samples"]
        for s, previous in zip(samples, original["samples"], strict=True):
            for key in ("u", "v", "x", "y", "z", "segment", "quality", "players"):
                self.assertEqual(s[key], previous[key])
        self.assertGreater(sum(bool(s["display_players"]) for s in samples),
                           sum(any(p["position"] for p in s["players"]) for s in samples))

        def xyz(p):
            return [p[k] for k in "xyz"]

        a, b = samples[68:70]
        self.assertNotEqual(a["segment"], b["segment"])
        self.assertEqual(a["display"]["run"], b["display"]["run"])
        self.assertLess(dist(xyz(a["display"]), xyz(b["display"])), dist(xyz(a), xyz(b))*.5)
        # The opening descent is near the server's hand. Later a wide
        # return is briefly out of view on the left side of the broadcast.
        self.assertEqual(samples[0]["phase"], "serve")
        self.assertTrue(all(s["display"]["y"] < -1.37 for s in samples[:6]))
        self.assertTrue(all(s["phase"] == "recovery" and s["display"]["kind"] == "bridge"
                            and s["u"] is None for s in samples[147:154]))
        self.assertEqual(samples[146]["display"]["run"], samples[154]["display"]["run"])
        self.assertLess(samples[150]["display"]["y"], samples[146]["display"]["y"])
        self.assertLess(samples[150]["display"]["y"], samples[154]["display"]["y"])
        self.assertIsNone(samples[175]["display"])

    def test_frame_ranges_and_non_destructive_manual_contact_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            server = make_server(directory, 0)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def request(method, path, data=None, headers=None):
                    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
                    try:
                        connection.request(method, path, body=json.dumps(data) if data is not None else None,
                                           headers=headers or {"Content-Type": "application/json"})
                        response = connection.getresponse()
                        return response.status, response.read()
                    finally:
                        connection.close()

                def wait_for_job(payload):
                    job = json.loads(payload)["job_id"]
                    deadline = time.monotonic()+60
                    while time.monotonic() < deadline:
                        status = json.loads(request("GET","/api/jobs/"+job)[1])
                        if status["status"] in ("failed", "done"):
                            self.assertEqual(status["status"], "done", status)
                            return json.loads(request("GET", "/api/sessions/"+status["session_id"])[1])
                        time.sleep(.05)
                    self.fail("本地视频解析超时")

                prefix = "/api/sessions/wtt-side"
                code, body = request("GET", prefix)
                self.assertEqual(code, 200)
                baseline = json.loads(body)
                self.assertEqual(baseline["presentation_version"], 1)
                self.assertEqual(len(baseline["watch"]["rallies"]), 1)
                self.assertTrue(any(f["speed_kmh"] > 0 for f in baseline["watch"]["flights"]))
                self.assertTrue(all("net" not in f for f in baseline["watch"]["flights"]))
                added = [s for s in baseline["samples"] if s["z"] is None and s["display"]]
                self.assertGreater(len(added), 30)
                self.assertTrue(all(isfinite(s["display"][k]) for s in added for k in "xyz"))
                event = baseline["events"][0]
                fid = event["frame"]
                code, frame = request("GET", f"{prefix}/frame/{fid}.jpg")
                self.assertEqual((code, frame[:2]), (200, b"\xff\xd8"))
                code, clip = request("GET", prefix+"/video", headers={"Range":"bytes=0-63"})
                self.assertEqual((code, len(clip)), (206, 64))
                edit = {"frame":fid, "u":event["u"], "v":event["v"]}
                code, body = request("POST",prefix+"/refine",{"contact_edits":[edit]})
                self.assertEqual(code, 202)
                revision = wait_for_job(body)
                self.assertEqual(revision["parent_id"], "wtt-side")
                self.assertEqual(revision["presentation_version"], 1)
                self.assertTrue(revision["watch"]["flights"])
                self.assertTrue(all("phase" in s and "display" in s for s in revision["samples"]))
                self.assertTrue(revision["samples"][fid]["display"])
                self.assertTrue(any(e["frame"]==fid and e["source"]=="manual" for e in revision["events"]))
                self.assertEqual(json.loads(request("GET",prefix)[1])["events"], baseline["events"])
                for field in ("id","title","events","samples","segments","calibration"):
                    self.assertIn(field, revision)

                # Import a new real-video excerpt, exercising the normal inference entry point.
                source = check_source(server.app.library.load("wtt-side")["input"]["source"])
                excerpt = Path(directory) / "测试 回合.mp4"
                with av.open(str(source)) as original, av.open(str(excerpt), "w") as output:
                    stream = output.add_stream("libx264", rate=25)
                    stream.width, stream.height, stream.pix_fmt = 960, 540, "yuv420p"
                    for i, picture in enumerate(original.decode(video=0)):
                        if i == 8:
                            break
                        picture = picture.reformat(width=960, height=540)
                        picture.pts = None
                        for packet in stream.encode(picture):
                            output.mux(packet)
                    for packet in stream.encode():
                        output.mux(packet)
                code, body = request("POST","/api/process",{"path":str(excerpt),"players":False})
                self.assertEqual(code, 202)
                new = wait_for_job(body)
                self.assertEqual((new["width"], new["height"], new["frame_count"]), (960, 540, 8))
                self.assertEqual(new["ball_source"], "detector")
                self.assertEqual(new["presentation_version"], 1)
                self.assertEqual(new["watch"]["version"], 2)
                self.assertTrue(any(p["u"] is not None for p in new["samples"]))
                self.assertEqual(len(new["video_sha256"]), 64)
            finally:
                server.shutdown()
                server.server_close()
                server.app.worker.shutdown()
                thread.join()
