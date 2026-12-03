import json
import cv2
import numpy as np
from experiment_v2 import ROOT,MANIFEST,DATA,GT,hit
from sweep_kinks import run
O=ROOT/'dev_pingpang'/'iteration2'
if __name__=='__main__':
    boxes=json.loads((O/'public_geometry.json').read_text());s,pred=run(boxes,jump=15,ratio=.5)
    tiles=[]
    for v in MANIFEST:
        pp=[p for p in pred[v['video_id']] if not any(hit(p,g) for g in GT[v['video_id']])]
        if not pp:continue
        cap=cv2.VideoCapture(str(DATA/v['path']));frames=[]
        while True:
            ok,im=cap.read()
            if not ok:break
            frames.append(im)
        cap.release()
        for p in pp:
            fid=p['frame_id'];x,y=round(p['x']),round(p['y']);views=[]
            for f in [fid-2,fid,fid+2]:
                im=frames[max(0,min(f,len(frames)-1))]
                crop=im[max(0,y-100):min(1080,y+100),max(0,x-130):min(1920,x+130)].copy()
                cv2.circle(crop,(min(x,130),min(y,100)),3,(0,0,255),1)
                crop=cv2.resize(crop,(260,200));cv2.putText(crop,str(f),(5,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1);views.append(crop)
            tile=np.hstack(views);cv2.putText(tile,v['video_id'],(5,194),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2);tiles.append(tile)
    cv2.imwrite(str(O/'false_events.jpg'),np.vstack(tiles))
