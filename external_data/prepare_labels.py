"""Index annotation-only data; keep source event and visibility definitions separate."""
import csv, json, zipfile, io
from collections import Counter
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
p=root/'openttgames'
with (p/'events120.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','source_split','frame120','event','x','y','has_xy'])
    counts=Counter()
    for path in sorted(p.glob('*.zip')):
        name=path.stem
        ext=json.loads((root/'extended'/(name+'.json')).read_bytes())
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for file in ['ball_markup.json','events_markup.json']:
                d=p/name
                d.mkdir(exist_ok=True)
                (d/file).write_bytes(z.read(file))
        b=json.loads((d/'ball_markup.json').read_bytes())
        e=json.loads((d/'events_markup.json').read_bytes())
        split='train' if name.startswith('game') else 'test'
        for k,v in sorted(e.items(),key=lambda pair:int(pair[0])):
            pt=b.get(k,{'x':-1,'y':-1})
            x,y=pt['x'],pt['y']
            ok=0<=x<1920 and 0<=y<1080
            counts[split,v,ok]+=1
            w.writerow([name,split,k,v,x,y,int(ok)])
    print(counts)
p=root/'augsburg'
with zipfile.ZipFile(p/'tthq.zip') as z,(p/'tthq_bounces.csv').open('w',newline='') as f:
    assert z.testzip() is None
    w=csv.writer(f)
    w.writerow(['clip','frame_start','frame_end','frame_mid','x','y','has_xy'])
    stats=Counter()
    def rows(file):
        return csv.DictReader(z.read(file).decode().splitlines()[1:],delimiter=';')
    for file in sorted(z.namelist()):
        if not file.endswith('_events.csv') or 'old_' in file:continue
        name=Path(file).name.split('_')[0]
        groups=[]
        for row in rows(file):
            if row['event']!='Bounce':continue
            i=int(row['frame'])
            if groups and i==groups[-1][-1]+1:groups[-1].append(i)
            else:groups.append([i])
        points={}
        for r in rows(file.replace('_events','_keypoints')):
            if float(r['ball center_flag'])!=0:
                points[int(r['frame'])]=[float(r['ball center_x']),float(r['ball center_y'])]
            if any(float(r['%02d_flag'%j])!=0 for j in range(1,14)):stats['table_frames']+=1
        stats['ball_frames']+=len(points)
        for g in groups:
            ok=all(i in points for i in g)
            xy=np.mean([points[i] for i in g],axis=0).tolist() if ok else ['','']
            stats['bounces']+=1
            stats['xy']+=int(ok)
            w.writerow([name,g[0],g[-1],np.mean(g),*xy,int(ok)])
    print(stats)
with zipfile.ZipFile(p/'ttst.zip') as z,(p/'ttst_tracks.csv').open('w',newline='') as f:
    assert z.testzip() is None
    w=csv.writer(f)
    w.writerow(['trajectory','sample','t','u','v'])
    total=0
    for file in sorted(z.namelist()):
        if not file.endswith('r_img.npy'):continue
        uv=np.load(io.BytesIO(z.read(file)),allow_pickle=False)
        t=np.load(io.BytesIO(z.read(file.replace('r_img','times'))),allow_pickle=False)
        assert uv.shape==(len(t),2)
        for j,(x,y) in enumerate(uv):
            w.writerow([file.split('/')[1],j,t[j],x,y])
        total+=len(t)
    print('TTST',total)
