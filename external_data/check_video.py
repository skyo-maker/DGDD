"""Decode outputs, check exact timeline, and compare sampled luma to source frame list."""
import json,sys
from pathlib import Path
import numpy as np
from prepare_video import root, av
sys.path.insert(0,str(root.parent/'participant/pingpang'))
from core.dataset import load_manifest
from validate import validate_predictions
for split in sys.argv[1:] or ['validation','train']:
    d=root/'landing25'/split
    videos=load_manifest(d/'manifest.json')
    report=validate_predictions(d/'gt_public.jsonl',videos)
    assert not report['n_errors'],report
    report['alignment']={}
    for meta in videos:
        def sample(video, stride):
            with av.open(str(video)) as c:
                v=c.streams.video[0]
                v.thread_count=6
                v.thread_type='AUTO'
                assert (v.width,v.height,v.average_rate)==(1920,1080,120 if stride else 25)
                a={}
                if stride and v.frames>12000:
                    # The original was fully decoded by the converter. Seek for spot checks.
                    for sec in range(0,meta.n_frames//25,60):
                        pts=int(sec/v.time_base)
                        c.seek(pts,stream=v)
                        frame=next(f for f in c.decode(video=0) if f.pts>=pts)
                        assert frame.pts==pts
                        a[sec]=frame.to_ndarray(format='gray')[::8,::8].astype(float)
                    return a
                for i,frame in enumerate(c.decode(video=0)):
                    assert abs(float(frame.pts*frame.time_base)*v.average_rate-i)<.01
                    if (stride and i%120==0) or (not stride and i%25==0):
                        a[len(a)]=frame.to_ndarray(format='gray')[::8,::8].astype(float)
                assert i+1==v.frames
                if not stride:assert i+1==meta.n_frames
                return a
        dst=sample(d/meta.path,False)
        src=sample(root/'openttgames'/Path(meta.path).name,True)
        errors=[np.mean(abs(dst[k]-im)) for k,im in src.items()]
        assert max(errors)<10
        report['alignment'][meta.video_id]=dict(frames=meta.n_frames,compared=len(errors),max_luma_mae=max(errors))
    print(report)
    (d/'checks.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
