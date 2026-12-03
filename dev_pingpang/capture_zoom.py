"""One extra 1.5x view of the inferred table area for occlusion ablation."""
import json
import numpy as np
import cv2
from run_candidate import ROOT,GpuModel
from participant.ball_detector import BallDetector
from core.decoder import decode_video
from core.types import VideoMeta
from experiment_v2 import MANIFEST,DATA

if __name__=='__main__':
    O=ROOT/'dev_pingpang'/'iteration2';boxes=json.loads((O/'public_geometry.json').read_text());result={}
    model=GpuModel(ROOT/'participant'/'pingpang'/'participant'/'weights'/'ball.onnx')
    det=BallDetector(model.infer,'ball.onnx')
    for v in MANIFEST:
        b=boxes[v['video_id']];x=int(np.clip((b[0]+b[2])/2-640,0,640));y=int(np.clip((b[1]+b[3])/2-360,0,360))
        det.reset();pts=[]
        for fid,im in decode_video(VideoMeta.from_entry(v),str(DATA),'cpu'):
            p=det.detect(im[y:y+720,x:x+1280],1280,720)
            if p is not None and fid>=1:pts.append(dict(frame_id=fid-1,x=p['x']+x,y=p['y']+y,confidence=p['conf']))
        p=det.flush_last(1280,720)
        if p is not None:pts.append(dict(frame_id=v['n_frames']-1,x=p['x']+x,y=p['y']+y,confidence=p['conf']))
        result[v['video_id']]=pts;print(v['video_id'],len(pts),flush=True)
    (O/'zoom_tracks.json').write_text(json.dumps(result))
