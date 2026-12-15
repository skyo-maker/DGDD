"""Evaluate the actual extracted overlay on the 5060, or rescore a complete run."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from package_runtime import ARCHIVE, ROOT, audit


def score_run(folder):
    from experiment_v2 import MANIFEST, GT, score_counts, records
    run = json.loads((folder/'run_status.json').read_text(encoding='utf8'))
    expected = {v['video_id']: v['n_frames'] for v in MANIFEST}
    if (run['status'] != 'ok' or run['validation']['n_errors'] or
            {v['video_id']: v['frames'] for v in run['videos'] if v['status'] == 'ok'} != expected):
        raise ValueError('Scoring requires a successful validated run of every public frame')
    pred_path = folder/'predictions.jsonl'
    pred = defaultdict(list)
    for p in records(pred_path):
        pred[p['video_id']].append(p)

    truth = GT
    mirror = run['solution_info'].get('evaluation_transform') == 'horizontal_mirror'
    if mirror:
        truth = {v['video_id']: [dict(g, x=v['width']-1-g['x']) for g in GT[v['video_id']]]
                 for v in MANIFEST}

    def summarize(ignore):
        counts = score_counts(pred, truth, ignore)
        angles = counts['by_angle']
        return dict(accuracy_85=85*sum(a['f1'] for a in angles.values())/len(angles), **counts)

    report = summarize('any')
    fps = run['performance']['infer_fps']
    report.update(transform='horizontal_mirror' if mirror else 'original',
                  ignore_sensitivity_85={k: summarize(k)['accuracy_85'] for k in ('one_to_one', 'none')},
                  infer_fps=fps, clears_local_speed_gate=fps > 20,
                  conditional_total=report['accuracy_85']+15 if fps > 20 else None,
                  prediction_sha256=hashlib.sha256(pred_path.read_bytes()).hexdigest())
    (folder/'score_85.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(f"Public accuracy {report['accuracy_85']:.4f}/85; {fps} FPS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--mirror-stress', choices=['v2', 'v3'],
                        help='Offline sensitivity check: flip every RGB frame and its GT x coordinate')
    args = parser.parse_args()
    if args.output is None:
        suffix = f'{args.mirror_stress}_mirror' if args.mirror_stress else 'v3'
        args.output = ROOT/'out'/f'pingpang_{suffix}'
    if not args.score_only:
        import run_candidate as adapter
        # The framework is the original one. Only participant.* resolves from the zip.
        with TemporaryDirectory() as tmp:
            archive = ARCHIVE
            if args.mirror_stress == 'v2':
                archive = Path(tmp)/'baseline.zip'
                subprocess.run(['git', 'archive', '--format=zip', '-o', str(archive), '6f575ae',
                                'participant/pingpang/participant'], cwd=ROOT, check=True)
            else:
                audit()
            with ZipFile(archive) as z:
                z.extractall(tmp)
            task = Path(tmp)/'participant/pingpang'
            sys.path.insert(0, str(task))
            from participant import solution
            if Path(solution.__file__).resolve() != (task/'participant/solution.py').resolve():
                raise RuntimeError('Unexpected participant import path')
            if args.mirror_stress:
                import numpy as np
                class MirrorEvaluation(solution.Solution):
                    def prepare(self, context):
                        super().prepare(context)
                        context.info['evaluation_transform'] = 'horizontal_mirror'

                    def process_frame(self, frame_rgb, frame_meta):
                        return super().process_frame(np.ascontiguousarray(frame_rgb[:, ::-1]), frame_meta)
                solution.Solution = MirrorEvaluation
            rc = adapter.main(['--input', str(ROOT/'participant/pingpang/public_data'),
                               '--output', str(args.output), '--solution', 'participant.solution:Solution',
                               '--decoder', 'cpu'])
            if rc:
                return rc
    score_run(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
