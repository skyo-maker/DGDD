"""Record release checksums and compare all local baselines with FPS x4."""
import json
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from experiment_v2 import ROOT,score

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

comparisons={}
for name in ['pingpang_gpu_ort','pingpang_threaded','pingpang_v2']:
    folder=ROOT/'out'/name
    pred=defaultdict(list)
    for line in (folder/'predictions.jsonl').read_text().splitlines():
        p=json.loads(line);pred[p['video_id']].append(p)
    status=json.loads((folder/'run_status.json').read_text(encoding='utf8'))
    comparisons[name]=score(pred,status['performance']['infer_fps'])
(ROOT/'dev_pingpang'/'iteration2'/'comparison_x4.json').write_text(json.dumps(comparisons,ensure_ascii=False,indent=2),encoding='utf8')
for name,s in comparisons.items():print(name,round(s['accuracy'],4),s['local_fps'],round(s['total_score'],4))

base=ROOT/'participant'/'pingpang'/'participant'
files=[base/'__init__.py',base/'solution.py',base/'event_logic.py',base/'ball_detector.py',base/'table_detector.py',base/'configs'/'inference.json',base/'weights'/'ball.onnx',base/'weights'/'table.onnx']
manifest={'files':{str(p.relative_to(ROOT)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in files},'archive':None}
archive=ROOT/'out'/'pingpang_v2_runtime_overlay.zip'
if archive.exists():manifest['archive']={'path':str(archive),'bytes':archive.stat().st_size,'sha256':digest(archive)}
(ROOT/'out'/'pingpang_v2_release.json').write_text(json.dumps(manifest,indent=2))

sys.path[:0]=[str(ROOT/'out'/'export_deps')]
import onnx
for p in files:
    if p.suffix=='.onnx':
        m=onnx.load(p);onnx.checker.check_model(m)
        print(p.name,'IR',m.ir_version,'opsets',[(o.domain,o.version) for o in m.opset_import],digest(p))
