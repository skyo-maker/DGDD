"""Read-only visual QA of table estimates on the development videos."""
import json
import cv2
import numpy as np
import torch
import argparse
from train_geometry import GeometryNet,decode,ROOT,SIZE,OUT
from experiment_v2 import MANIFEST,DATA

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='geometry_group');args=ap.parse_args()
    torch.set_num_threads(4)
    net=GeometryNet().eval()
    net.load_state_dict(torch.load(OUT/(args.model+'.pt'),map_location='cpu',weights_only=True))
    result={};tiles=[]
    for v in MANIFEST:
        cap=cv2.VideoCapture(str(DATA/v['path']));samples=[];thumb=None
        for fid in range(min(v['n_frames'],61)):
            ok,frame=cap.read()
            if not ok:break
            if fid in [0,20,40,60]:
                if thumb is None:thumb=frame.copy()
                x=cv2.cvtColor(cv2.resize(frame,SIZE),cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()/255
                with torch.no_grad():b=decode(net(torch.from_numpy(x[None]).float()).numpy())[0]
                samples.append(b)
        cap.release();box=np.median(samples,axis=0)*([v['width'],v['height']]*2)
        result[v['video_id']]=box.tolist()
        tile=cv2.resize(thumb,(480,270));x1,y1,x2,y2=np.rint(box/4).astype(int)
        cv2.rectangle(tile,(x1,y1),(x2,y2),(0,255,255),2)
        cv2.putText(tile,v['video_id'],(10,24),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        tiles.append(tile)
    (OUT/'public_geometry.json').write_text(json.dumps(result,indent=2))
    cv2.imwrite(str(OUT/'public_geometry.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
if __name__=='__main__':main()
