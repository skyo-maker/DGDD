"""Model uncertainty and fit-window experiments, all on declared dev data."""
import json
from math import ceil
import numpy as np
from experiment_v2 import ROOT,MANIFEST,load_tracks,score,GT,hit
from zoom_study import event_box
O=ROOT/'dev_pingpang'/'iteration2'

def fit_events(points,n_frames,window=3,regularization=0,fix=False):
    pts=np.array([[p['frame_id'],p['x'],p['y']] for p in points if p['confidence']>=.65]);result=[]
    if len(pts)<4:return result
    accel=[]
    for a,b,c in zip(pts,pts[1:],pts[2:]):
        if b[0]-a[0]==c[0]-b[0]==1:accel.append(c[2]-2*b[2]+a[2])
    gravity=max(.5,float(np.median(accel))/2) if accel else 1.5
    for center in np.arange(1,n_frames-1,.25):
        sub=pts[np.abs(pts[:,0]-center)<=window];t=sub[:,0]-center
        if len(t)<5 or sum(t<0)<2 or sum(t>0)<2:continue
        A=np.column_stack([t*0+1,t,np.maximum(t,0),t*t])
        Ar=np.vstack([A,[0,0,0,regularization]]) if regularization else A
        target=np.vstack([sub[:,1:],[0,regularization*gravity]]) if regularization else sub[:,1:]
        fit=np.linalg.lstsq(Ar,target,rcond=None)[0]
        residual=np.sqrt(np.mean((A@fit-sub[:,1:])**2))
        vx,vy=fit[1];dx,dy=fit[2]
        if dy>=-3:continue
        result.append(dict(frame_id=int(ceil(center)),x=float(fit[0,0]),y=float(fit[0,1]),t=float(center),jump=float(-dy),dx=float(dx),vx=float(vx),vy=float(vy),error=float(residual),accel=float(fit[3,1]),score=float(-dy/(1+residual))))
    return result

def choose(cand,rows,jump=15):
    selected=[]
    for p in sorted(cand,key=lambda p:-p['score']):
        j=p['jump']
        if j<jump or p['error']>6 or abs(p['dx'])>.5*j:continue
        if not (-.8<=p['accel']<=6) or p['vy']<-8:continue
        if p['vx']*(p['vx']+p['dx'])<0 and min(abs(p['vx']),abs(p['vx']+p['dx']))>8:continue
        b=event_box(rows,p['t'])
        if not (b[0]-20<=p['x']<=b[2]+20 and b[1]-20<=p['y']<=b[3]+20):continue
        if any(abs(p['t']-q['t'])<3 for q in selected):continue
        selected.append(p)
    return selected

if __name__=='__main__':
    geometry=json.loads((O/'dynamic_geometry.json').read_text());orig=load_tracks()
    for name,tracks in [('original',orig),('vote',json.loads((O/'vote_tracks.json').read_text()))]:
        for window in [2.5,3,3.5,4]:
            for ridge in [0,1,2,4]:
                cand={v['video_id']:fit_events(tracks[v['video_id']],v['n_frames'],window,ridge) for v in MANIFEST}
                pred={vid:choose(pp,geometry[vid]) for vid,pp in cand.items()}
                s=score(pred)
                print(name,window,ridge,round(s['accuracy'],3),[(r['tp'],r['fp'],r['fn']) for r in s['by_angle'].values()],flush=True)
                (O/f'physical_{name}_{window}_{ridge}.json').write_text(json.dumps(cand))
