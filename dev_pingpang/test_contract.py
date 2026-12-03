"""Focused checks for original-frame alignment, bounds and event grouping."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "participant" / "pingpang"))
from participant.ball_detector import BallDetector  # noqa: E402
from participant.event_logic import BallPoint, infer_events  # noqa: E402


def heat_at(x, y):
    out = np.zeros((1,3,288,512), np.float32)
    out[0,1,y,x] = .99
    return out


for width,height in [(1920,1080),(1266,720),(1280,720)]:
    for x,y in [(0,0),(511,287),(256,144)]:
        det = BallDetector(lambda _: heat_at(x,y), ROOT/"participant"/"pingpang"/
                           "participant"/"weights"/"ball.onnx")
        point = det.detect(np.zeros((height,width,3),np.uint8),width,height)
        assert point is not None
        assert abs(point["x"]-x*width/512)<.001
        assert abs(point["y"]-y*height/288)<.001
        assert 0<=point["x"]<width and 0<=point["y"]<height

points=[BallPoint(i,float(x),float(y),1) for i,(x,y) in enumerate(
    [(20,10),(30,20),(40,30),(50,20),(60,10),
     (70,20),(80,30),(90,20),(100,10)])]
events=infer_events(points,1266,720,len(points))
assert [p.frame_id for p in events]==[2,6], events
racket=[BallPoint(0,10,10,1),BallPoint(1,20,20,1),BallPoint(2,10,10,1)]
assert infer_events(racket,1266,720,3)==[]
print("contract checks passed")
