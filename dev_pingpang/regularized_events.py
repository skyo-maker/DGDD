"""Local physical fit: perspective acceleration with a regularized impulse.

Do not let poorly constrained four-parameter fits invent horizontal reversals.
"""
import json
from math import floor
import numpy as np
from experiment_v2 import ROOT,MANIFEST,load_tracks,GT,hit,score
O=ROOT/'dev_pingpang'/'iteration2'

def candidates(points,n_frames):
    pts=np.array([[p['frame_id'],p['x'],p['y']] for p in points if p['confidence']>=.55])
    result=[]
    if len(pts)<4:return result
    for center in np.arange(1,n_frames-1,.25):
        sub=pts[np.abs(pts[:,0]-center)<=3]
        if len(sub)<5 or sum(sub[:,0]<center)<2 or sum(sub[:,0]>center)<2:continue
        t=sub[:,0]-center
        A=np.column_stack([t*0+1,t,np.maximum(t,0),t*t])
        fit=np.linalg.lstsq(A,sub[:,1:],rcond=None)[0]
        # Penalize only the unstable horizontal impulse, not vertical contact.
        Ax=np.vstack([A,[0,0,1.5,0]])
        fit[:,0]=np.linalg.lstsq(Ax,np.r_[sub[:,1],0],rcond=None)[0]
        err=np.sqrt(np.mean((A@fit-sub[:,1:])**2))
        vx,vy=fit[1];dx,dy=fit[2];jump=-dy
        if jump<5:continue
        result.append(dict(frame_id=int(floor(center+.5)),x=float(fit[0,0]),y=float(fit[0,1]),t=float(center),
                           jump=float(jump),dx=float(dx),vx=float(vx),vy=float(vy),error=float(err),
                           accel=float(fit[3,1]),score=float(jump/(1+err))))
    return result

def select(cand,box,jump=15,margin=25,relative_error=.08):
    result=[]
    for p in sorted(cand,key=lambda p:-p['score']):
        j=p['jump']
        if j<jump or p['error']>max(3,relative_error*j):continue
        if not (-1-.025*j<=p['accel']<=2+.12*j) or p['vy']<-.25*j:continue
        if abs(p['dx'])>.5*j:continue
        if p['vx']*(p['vx']+p['dx'])<0 and min(abs(p['vx']),abs(p['vx']+p['dx']))>3:continue
        x1,y1,x2,y2=box
        if not (x1-margin<=p['x']<=x2+margin and y1-margin<=p['y']<=y2+margin):continue
        if any(abs(p['t']-q['t'])<3 for q in result):continue
        q=p.copy();q['frame_id']=int(np.ceil(p['t']));result.append(q)
    return sorted(result,key=lambda p:p['t'])

if __name__=='__main__':
    boxes=json.loads((O/'public_geometry.json').read_text())
    for mode in ['original','vote','fill']:
        orig=load_tracks();votes=json.loads((O/'vote_tracks.json').read_text())
        if mode=='original':tracks=orig
        elif mode=='vote':tracks=votes
        else:
            tracks={}
            for vid,pp in orig.items():
                frames={p['frame_id'] for p in pp};tracks[vid]=sorted(pp+[p for p in votes[vid] if p['frame_id'] not in frames],key=lambda p:p['frame_id'])
        cand={v['video_id']:candidates(tracks[v['video_id']],v['n_frames']) for v in MANIFEST}
        pred={vid:select(pp,boxes[vid]) for vid,pp in cand.items()}
        s=score(pred);print(mode,round(s['accuracy'],3),s['by_angle'])
        (O/(mode+'_reg_candidates.json')).write_text(json.dumps(cand))
        (O/(mode+'_reg_predictions.json')).write_text(json.dumps(pred))
        (O/(mode+'_reg_tracks.json')).write_text(json.dumps(tracks))
        for vid,pp in pred.items():
            fp=[p['frame_id'] for p in pp if not any(hit(p,g) for g in GT[vid])]
            fn=[g['frame_id'] for g in GT[vid] if g.get('valid',True) and not any(hit(p,g) for p in pp)]
            if fp or fn:print(vid,'FP',fp,'FN',fn)
