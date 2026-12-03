import json
import cv2
import numpy as np
import torch
from train_geometry import ROOT,OUT,SIZE,GeometryNet,decode
from experiment_v2 import MANIFEST,DATA

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1)
    net=GeometryNet().eval();net.load_state_dict(torch.load(OUT/'geometry_all.pt',map_location='cpu',weights_only=True))
    result={}
    for v in MANIFEST:
        cap=cv2.VideoCapture(str(DATA/v['path']));rows=[]
        for fid in range(v['n_frames']):
            ok,im=cap.read()
            if not ok:break
            if fid%20:continue
            x=cv2.cvtColor(cv2.resize(im,SIZE),cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()/255
            with torch.no_grad():z=net(torch.from_numpy(x[None]).float()).numpy()
            b=decode(z)[0]*[1920,1080,1920,1080]
            rows.append(dict(frame_id=fid,box=b.tolist(),max_prob=float(1/(1+np.exp(-z.max())))))
        cap.release();result[v['video_id']]=rows
    (OUT/'dynamic_geometry.json').write_text(json.dumps(result))
