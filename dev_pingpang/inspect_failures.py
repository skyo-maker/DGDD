import json
import numpy as np
from experiment_v2 import ROOT,GT,load_tracks
O=ROOT/'dev_pingpang'/'iteration2'
tracks=load_tracks();props=json.loads((O/'kinks.json').read_text());votes=json.loads((O/'vote_tracks.json').read_text())
for vid,fid in [('v000028',35),('v000066',2),('v000085',65),('v000085',113),('v000094',43),('v000094',79),('v000106',7),('v000106',134),('v000106',158)]:
    print('\n',vid,fid)
    print('GT', [g for g in GT[vid] if abs(g['frame_id']-fid)<=1])
    for name,data in [('middle',tracks),('vote',votes)]:
        print(name,[(p['frame_id'],round(p['x'],1),round(p['y'],1)) for p in data[vid] if abs(p['frame_id']-fid)<=4])
    near=[p for p in props[vid] if abs(p['t']-fid)<=1]
    for p in sorted(near,key=lambda p:-p['score'])[:3]:print({k:round(v,2) for k,v in p.items()})
