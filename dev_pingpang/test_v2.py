"""Physical counterexamples, coordinate scaling, and full lifecycle alignment."""
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'participant'/'pingpang'))
from core.types import VideoMeta,RunContext
from core import trt
from participant.event_logic import BallPoint,infer_events
from participant import solution as module

# Contact does not reverse image y: incoming/outgoing slopes both positive.
for width,height in [(1920,1080),(1280,720),(1266,720)]:
    points=[]
    for f in range(16):
        t=f-6.25
        x=1000+18*t;y=480+40*t-30*max(t,0)+t*t
        points.append(BallPoint(f,x*width/1920,y*height/1080,1.0))
    events=infer_events(points,width,height,16)
    assert len(events)==1,events
    e=events[0]
    assert abs(e.frame_id-7)<=1 and abs(e.x-1000*width/1920)<15
    assert abs(e.y-480*height/1080)<15
    assert 0<=e.x<width and 0<=e.y<height
assert infer_events([],1920,1080,0)==[]
assert infer_events([BallPoint(0,1,1,1),BallPoint(1,2,4,1)],1920,1080,2)==[]

class EchoBall:
    def infer(self,x):
        out=np.zeros((1,3,288,512),np.float32)
        for c in range(3):
            value=int(round(float(x[0,3*c,0,0]*.229+.485)*255))
            out[0,c,30,20+value]=1
        return out
class EmptyTable:
    def infer(self,x):return np.full((1,1,48,80),-10,np.float32)

trt.load_or_build=lambda path,*a,**k:(EchoBall() if path.stem=='ball' else EmptyTable(),'fake')
captured=[]
original=module.infer_events
module.infer_events=lambda points,*a,**k:captured.append(points[:]) or []
solution=module.Solution();solution.prepare(RunContext('',str(ROOT/'out'/'test_v2'),'cpu'))
try:
    for offset in [1,20]:
        meta=VideoMeta('arbitrary_identifier','unused','unused',25,640,360,9)
        solution.reset(meta)
        for f in range(9):
            solution.process_frame(np.full((360,640,3),f+offset,np.uint8),{'frame_id':f,'width':640,'height':360})
        assert solution.finish_video(meta)==[]
        points=captured[-1]
        assert [p.frame_id for p in points]==list(range(9))
        for f,p in enumerate(points):
            assert abs(p.x-(20+f+offset)*1920/512)<1e-5,(f,p)
            assert abs(p.y-30*1080/288)<1e-5
finally:
    solution.worker.shutdown(wait=True)
    module.infer_events=original
print('V2 physical, scaling, first/last-frame voting and two-video reset checks passed')
