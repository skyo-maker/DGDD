"""Explore sub-frame piecewise trajectory fits, with all outputs auditable."""
import json
import numpy as np
from experiment_v2 import ROOT, MANIFEST, GT, score, load_tracks, hit

def proposals(points,n_frames,window=3,quadratic=True):
    pts=np.array([[p['frame_id'],p['x'],p['y']] for p in points if p['confidence']>=.65])
    result=[]
    for center in np.arange(1,n_frames-1,.25):
        subset=pts[np.abs(pts[:,0]-center)<=window]
        if len(subset)<5 or sum(subset[:,0]<center)<2 or sum(subset[:,0]>center)<2:continue
        t=subset[:,0]-center
        A=np.column_stack([t*0+1,t,np.maximum(t,0)]+([t*t] if quadratic else []))
        fit=np.linalg.lstsq(A,subset[:,1:],rcond=None)[0]
        residual=np.sqrt(np.mean((A@fit-subset[:,1:])**2))
        vx,vy=fit[1];dx,dy=fit[2]
        if dy>=-3:continue
        q=dict(frame_id=int(round(center)),x=float(fit[0,0]),y=float(fit[0,1]),t=float(center),
               jump=float(-dy),dx=float(dx),vx=float(vx),vy=float(vy),
               error=float(residual),accel=float(fit[3,1] if quadratic else 0),
               score=float(-dy/(1+residual)))
        result.append(q)
    return result

def select(candidates,jump=10,error=6,ratio=2,nms=3,table=None, **kw):
    out=[]
    for p in sorted(candidates,key=lambda p:-p['score']):
        if p['jump']<jump or p['error']>error or abs(p['dx'])>ratio*p['jump']:continue
        if p['vx']*(p['vx']+p['dx'])<0 and min(abs(p['vx']),abs(p['vx']+p['dx']))>8:continue
        if any(abs(p['t']-q['t'])<nms for q in out):continue
        if table is not None:
            x1,y1,x2,y2=table
            if not (x1-20<=p['x']<=x2+20 and y1-20<=p['y']<=y2+20):continue
        out.append(p)
    return sorted(out,key=lambda p:p['frame_id'])

if __name__=='__main__':
    tracks=load_tracks()
    props={v['video_id']:proposals(tracks[v['video_id']],v['n_frames']) for v in MANIFEST}
    (ROOT/'dev_pingpang'/'iteration2'/'kinks.json').write_text(json.dumps(props),encoding='utf8')
    for th in [8,12,16,20]:
        pred={v:select(pp,jump=th) for v,pp in props.items()}
        s=score(pred)
        print(th,round(s['accuracy'],2),s['by_angle'])
    pred={v:select(pp,jump=12) for v,pp in props.items()}
    for vid,pp in pred.items():
        print('\n'+vid)
        for p in pp:
            good=next((g['frame_id'] for g in GT[vid] if hit(p,g)),None)
            print('MATCH '+str(good) if good is not None else 'FP', {k:round(v,1) for k,v in p.items()})
