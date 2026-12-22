import asyncio
import json
from pathlib import Path
import struct
import unittest

import cv2
import numpy as np
from rally3d.geometry.camera import fit_camera
from server import Service, decode, setup
from stream import LiveTrack


def fake_infer(tensor):
    assert tensor.shape == (1, 9, 288, 512)
    heat = np.zeros((1, 3, 288, 512), np.float32)
    heat[0, 1, 180, 256] = .99
    return heat


def sample():
    with open("assets/side.mjpg", "rb") as f:
        return f.read(struct.unpack(">I", f.read(4))[0])


def corners():
    return json.loads(Path("assets/side.json").read_text())


class TrackTest(unittest.TestCase):
    def setUp(self):
        self.frame = decode(sample())
        self.cam = fit_camera(640, 360, np.array(corners())*[640,360])
        self.track = LiveTrack(self.cam, fake_infer)

    def test_middle_frame_timestamp_and_resync(self):
        push = self.track.push
        self.assertTrue(push(2, 1000, self.frame)["warmup"])
        answer = push(4, 1048, self.frame)
        self.assertEqual((answer["ack"],answer["seq"],answer["stamp"]), (4,2,1000))
        self.assertEqual(answer["uv"], [320.,225.])
        self.assertTrue(push(5, 1400, self.frame)["warmup"])
        self.assertFalse(self.track.rows)
        with self.assertRaises(ValueError):
            push(6, 1400, self.frame)
        with self.assertRaises(ValueError):
            push(5, 1440, self.frame)
        with self.assertRaises(ValueError):
            push(7, 1450, self.frame[:300])

    def test_bounded_memory_and_moving_ball(self):
        valid = 0
        for i in range(70):
            x,y = self.cam.project([0,1.27*np.sin(i*.28),.19])
            result = self.track.append(i,i*40,dict(x=x,y=y,conf=.98))
            valid += result["current"]
            json.dumps(result,allow_nan=False)
        self.assertGreater(valid,50)
        self.assertLessEqual(len(self.track.rows),26)
        self.assertTrue(result["trail"])
        for i in range(70,99):
            result = self.track.append(i,i*40,None)
        self.assertFalse(result["current"])
        self.assertFalse(result["trail"])

    def test_geometry_and_decoder(self):
        with self.assertRaises(ValueError):
            decode(b"bad")
        with self.assertRaises(ValueError):
            setup(sample(), [[0,0]]*4)
        np.testing.assert_allclose(setup(sample(),corners()).corners, self.cam.corners)


class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = Service(fake_infer, "secret")
        self.server = await asyncio.start_server(self.service.client, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()

    async def begin(self, key):
        r,w = await asyncio.open_connection("127.0.0.1",self.port)
        self.addAsyncCleanup(w.wait_closed)
        self.addCleanup(w.close)
        self.write(w,json.dumps(dict(v=1,key=key,corners=corners())).encode())
        return r,w

    def write(self,w,payload):
        w.write(struct.pack(">I",len(payload))+payload)

    async def read(self,r):
        n, = struct.unpack(">I",await r.readexactly(4))
        return json.loads(await r.readexactly(n))

    async def test_pairing_and_inference(self):
        bad,_ = await self.begin("invalid")
        self.assertEqual(await asyncio.wait_for(bad.read(1),2),b"")
        r,w = await self.begin("secret")
        self.assertTrue((await self.read(r))["ready"])
        busy,_ = await self.begin("secret")
        self.assertEqual((await self.read(busy))["error"],"busy")
        self.write(w,sample())
        self.assertEqual((await self.read(r))["source"],"manual")
        for i in range(2):
            self.write(w,struct.pack(">Iq",i,40*i)+sample())
            result = await self.read(r)
            self.assertEqual(result["ack"],i)
        self.assertEqual(result["seq"],0)
        w.close()
        await w.wait_closed()
        await asyncio.sleep(.02)

    async def test_limit(self):
        r,w = await self.begin("secret")
        self.assertTrue((await self.read(r))["ready"])
        w.write(struct.pack(">I",500000))
        self.assertEqual((await self.read(r))["error"],"corners")
        self.assertEqual(await asyncio.wait_for(r.read(1),2),b"")
