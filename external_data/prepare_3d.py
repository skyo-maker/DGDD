"""Convert measured trajectories to table coordinates and generate 25 Hz projections."""
import csv, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import h5py
import yaml

base=Path(__file__).resolve().parent
out=base/'trajectory3d'
out.mkdir(exist_ok=True)
cameras={}
with zipfile.ZipFile(base.parent/'out/table_tennis_3d_research/datasets/tt3d_evaluation.zip') as z:
    for view in ('side','oblique','back'):
        c=yaml.safe_load(z.read('data/evaluation/'+view+'.yaml'))
        k=np.array([[c['f'],0,c['w']/2],[0,c['f'],c['h']/2],[0,0,1]])
        theta=np.linalg.norm(c['rvec'])
        x,y,z_axis=c['rvec']/theta
        skew=np.array([[0,-z_axis,y],[z_axis,0,-x],[-y,x,0]])
        R=np.eye(3)+np.sin(theta)*skew+(1-np.cos(theta))*(skew@skew)
        c['P']=(k @ np.column_stack((R,c['tvec']))).tolist()
        cameras[view]=c
(out/'cameras.json').write_text(json.dumps(cameras,indent=2))
center=np.array([0.1325,1.7425,-0.461])
seen=set()
with (out/'index.csv').open('w',newline='') as file:
    writer=csv.writer(file)
    writer.writerow('id,split,n_raw,n_25hz,max_gap_frames,first_up_idx,first_up_t,x_m,y_m,z_m'.split(','))
    for source in ('lp7','lp9'):
        with h5py.File(str(base/'impacts'/(source+'.hdf5')),'r') as f:
            for name,g in sorted(f['processed'].items()):
                split=g.attrs['split']
                if isinstance(split,bytes):split=split.decode()
                assert split in ['train','val','test']
                d=out/split
                d.mkdir(exist_ok=True)
                p=g['positions'][:]-center
                fi=g['frame_indices'][:].astype(np.int64)
                assert np.isfinite(p).all() and np.all(np.diff(fi)>0)
                signature=hashlib.sha256(p.tobytes()).hexdigest()
                assert signature not in seen
                seen.add(signature)
                t=(fi-fi[0])/180.
                j=int(g.attrs['first_up_idx'])
                assert 0<=j<len(p)
                tt=np.arange(int(np.floor(t[-1]*25))+1)/25.
                xyz=np.column_stack([np.interp(tt,t,col) for col in p.T])
                cols=[tt,xyz]
                header='t,x,y,z'
                for view in ('side','oblique','back'):
                    c=cameras[view]
                    q=np.column_stack([xyz,np.ones(len(tt))]) @ np.array(c['P']).T
                    assert (q[:,2]>0).all()
                    u,v=(q[:,:2]/q[:,2:]).T
                    inside=(u>=0)&(u<c['w'])&(v>=0)&(v<c['h'])
                    cols.extend([u,v,inside])
                    header+=','+','.join(view+'_'+k for k in ('u','v','inside'))
                stem=name.replace('%','_')
                np.savetxt(str(d/(stem+'.csv')),np.column_stack(cols),delimiter=',',fmt='%.9f',header=header,comments='')
                writer.writerow([stem,split,len(fi),len(tt),int(max(np.diff(fi))),j,t[j]]+p[j].tolist())
print(len(seen))
