"""Run the unchanged official runner with a local Windows CUDA adapter.

Only this offline tool reads development GT, after inference has completed.
It records raw and user-requested fourfold FPS separately.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import run_candidate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='pingpang_v2');args=ap.parse_args()
    root=run_candidate.ROOT;out=root/'out'/args.output
    status=run_candidate.main(['--input',str(root/'participant'/'pingpang'/'public_data'),
                              '--output',str(out),'--solution','participant.solution:Solution','--decoder','cpu'])
    if status:return status
    from experiment_v2 import score
    predictions=defaultdict(list)
    for line in (out/'predictions.jsonl').read_text().splitlines():
        p=json.loads(line);predictions[p['video_id']].append(p)
    run=json.loads((out/'run_status.json').read_text(encoding='utf8'))
    report=score(predictions,run['performance']['infer_fps'])
    report['limitations']='Public development score, not hidden-test estimate; official ignore matching is not published.'
    (out/'score_x4.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
