"""Cache all three temporal heatmap outputs for localization ablations."""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
from run_candidate import ROOT,GpuModel
from participant.ball_detector import BallDetector
from core.decoder import decode_video
from core.types import VideoMeta
from experiment_v2 import MANIFEST,DATA

def peaks(heat):
    mask=(heat>.35).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    masses=np.bincount(labels.ravel(),weights=(heat*mask).ravel(),minlength=n);masses[0]=0
    out=[]
    for c in np.argsort(masses)[::-1][:3]:
        if not masses[c]>0:continue
        y,x=np.nonzero(labels==c);w=heat[y,x]
        out.append([float(np.dot(x,w)/w.sum()*1920/512),float(np.dot(y,w)/w.sum()*1080/288),float(w.max()),float(w.sum())])
    return out

if __name__=='__main__':
    model=GpuModel(ROOT/'participant'/'pingpang'/'participant'/'weights'/'ball.onnx')
    det=BallDetector(model.infer,'ball.onnx');result={}
    for v in MANIFEST:
        det.reset();rows=[]
        for fid,im in decode_video(VideoMeta.from_entry(v),str(DATA),'cpu'):
            heat=model.infer(det.build_input(im))[0]
            rows.append([peaks(h) for h in heat])
        for _ in range(2):
            heat=model.infer(det.build_flush_input())[0]
            rows.append([peaks(h) for h in heat])
        result[v['video_id']]=rows
        print(v['video_id'],len(rows),flush=True)
    (ROOT/'dev_pingpang'/'iteration2'/'multichannel.json').write_text(json.dumps(result))
