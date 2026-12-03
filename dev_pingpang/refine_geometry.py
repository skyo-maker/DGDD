"""Color refinement is conditioned on a learned table ROI, never full-image color."""
import json
import cv2
import numpy as np
from experiment_v2 import ROOT,MANIFEST,DATA,GT

def polygon(frame,box):
    im=cv2.resize(frame,(480,270))
    box=np.asarray(box)/4
    x1,y1,x2,y2=np.rint(box).astype(int)
    x1=max(0,x1-4);y1=max(0,y1-4);x2=min(480,x2+4);y2=min(270,y2+4)
    crop=im[y1:y2,x1:x2]
    if crop.size==0:return None
    lab=cv2.cvtColor(crop,cv2.COLOR_BGR2LAB).astype(np.float32)
    cv2.setRNGSeed(7)
    _,labels,centers=cv2.kmeans(lab.reshape(-1,3),5,None,(cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS,30,.5),3,cv2.KMEANS_PP_CENTERS)
    labels=labels.reshape(crop.shape[:2]);h,w=labels.shape
    options=[]
    for c in range(5):
        dist=np.linalg.norm(centers[:,1:]-centers[c,1:],axis=1)
        compatible=(dist<25)&(np.abs(centers[:,0]-centers[c,0])<85)
        mask=np.isin(labels,np.flatnonzero(compatible)).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:continue
        useful=[c for c in contours if cv2.contourArea(c)>.035*w*h]
        if not useful:continue
        area=sum(cv2.contourArea(c) for c in useful)
        hull=cv2.convexHull(np.concatenate(useful));ha=cv2.contourArea(hull)
        if ha<.15*w*h or ha>.94*w*h:continue
        center_bonus=cv2.pointPolygonTest(hull,(w/2,h/2),False)>=0
        score=area*(1 if center_bonus else .35)
        options.append((score,hull))
    if not options:return None
    hull=max(options,key=lambda x:x[0])[1].reshape(-1,2)
    return (hull+[x1,y1])*4

if __name__=='__main__':
    O=ROOT/'dev_pingpang'/'iteration2';boxes=json.loads((O/'public_geometry.json').read_text());result={};tiles=[]
    for v in MANIFEST:
        cap=cv2.VideoCapture(str(DATA/v['path']));ims=[]
        for f in range(min(v['n_frames'],61)):
            ok,im=cap.read()
            if not ok:break
            if f%10==0:ims.append(im)
        cap.release();im=np.median(ims,axis=0).astype(np.uint8)
        poly=polygon(im,boxes[v['video_id']]);result[v['video_id']]=None if poly is None else poly.tolist()
        tile=cv2.resize(im,(480,270))
        if poly is not None:cv2.polylines(tile,[np.rint(poly/4).astype(int)],True,(0,255,255),2)
        for g in GT[v['video_id']]:
            if g.get('valid',True):cv2.circle(tile,(int(g['x']/4),int(g['y']/4)),3,(0,255,0),-1)
        cv2.putText(tile,v['video_id'],(8,22),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2);tiles.append(tile)
    (O/'public_polygons.json').write_text(json.dumps(result))
    cv2.imwrite(str(O/'public_polygons.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
