"""Build a Rally3D benchmark archive with seeded noise (pixels, per axis)."""
from pathlib import Path
import numpy as np
import io, zipfile, json
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
d=here/'trajectory3d'
cameras=json.loads((d/'cameras.json').read_text())
rng=np.random.default_rng(20261215)
with zipfile.ZipFile(here.parent/'out/table_tennis_3d_research/datasets/tt3d_evaluation.zip') as z, \
     zipfile.ZipFile(d/'impacts_val_noise2.zip','w',zipfile.ZIP_DEFLATED) as result:
    result.writestr('README.txt','MPI launcher trajectories, CC BY 4.0, see ../impacts/LICENSE.txt. 25 Hz interpolation, TT3D cameras, sigma=2 px. Local validation subset only.')
    for view in cameras:
        name='data/evaluation/'+view+'.yaml'
        result.writestr(name,z.read(name))
    for file in sorted((d/'val').glob('*.csv')):
        a=np.loadtxt(file,delimiter=',',skiprows=1)
        for i,view in enumerate(('side','oblique','back')):
            uv=a[:,4+3*i:6+3*i]
            c=cameras[view]
            p=Rotation.from_rotvec(c['rvec']).apply(a[:,1:4])+c['tvec']
            assert np.max(np.abs(p[:,:2]/p[:,2:]*c['f']+[c['w']/2,c['h']/2]-uv))<1e-5
            s=io.StringIO()
            np.savetxt(s,np.column_stack([a[:,:4],uv+rng.normal(0,2,uv.shape)]),delimiter=',',header='Timestamp,X,Y,Z,u,v',comments='',fmt='%.9f')
            result.writestr('data/evaluation/'+view+'/'+file.name,s.getvalue())
