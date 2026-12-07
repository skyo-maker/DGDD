"""Video-only table tennis contact detection for the official Solution contract."""
from __future__ import annotations
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import cv2
import numpy as np
from core.types import Landing, RunContext, VideoMeta
from .ball_detector import BallDetector
from .event_logic import infer_events, sanitize_and_dedup_events, vote_trajectory
from .table_detector import TableDetector, refine_polygon
from .trajectory_viterbi import reconstruct_viterbi_trajectory
from .player_context import PlayerDetector
from .event_classifier import PatchEventVerifier
from .audio_verifier import AudioVerifier, try_extract_audio_from_video
from .robustness_p3 import (
    ShotBoundaryDetector,
    lock_deterministic_seeds,
    safe_call_infer_events,
    split_by_shot_boundaries,
)


class Solution:
    def prepare(self, context: RunContext) -> None:
        base = Path(__file__).resolve().parent
        self.config = json.loads((base / 'configs' / 'inference.json').read_text(encoding='utf8'))
        lock_deterministic_seeds(int(self.config.get('deterministic_seed', 42)))
        from core.trt import load_or_build
        # Keep TRT cache outside output_dir (/output > 1 GB causes exit 3) and :ro /participant.
        cache_root = Path('/tmp/trt_cache') if os.name != 'nt' else Path(tempfile.gettempdir()) / 'trt_cache'
        cache = cache_root / 'fp32'
        ball, ball_backend = load_or_build(base / 'weights' / 'ball.onnx', cache,
                                          input_name='input', shape=(1, 9, 288, 512), fp16=False, log=print)
        table, table_backend = load_or_build(base / 'weights' / 'table.onnx', cache,
                                            input_name='input', shape=(1, 3, 192, 320), fp16=False, log=print)
        self.det = BallDetector(ball.infer, base / 'weights' / 'ball.onnx')
        self.table = TableDetector(table.infer)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='vision')
        dummy = np.zeros((288, 512, 3), np.uint8)
        self.worker.submit(self.det.infer_candidates, self.det.build_input(dummy)).result()
        self.worker.submit(self.table.detect, self.table.prepare(dummy)).result()
        self.input_dir = context.input_dir
        self.player_det = PlayerDetector(stride=int(self.config.get('player_interval', 3)))
        patch_w = base / 'weights' / 'patch_verifier.pt'
        self.patch_verifier = (
            PatchEventVerifier(
                weights_path=patch_w,
                use_shadow_channel=bool(self.config.get('use_shadow_channel', True)),
                patch_size=int(self.config.get('patch_size', 128)),
            )
            if self.config.get('use_patch_verifier', False) and patch_w.is_file()
            else None
        )
        audio_w = base / 'weights' / 'audio_cnn.pt'
        self.audio_verifier = (
            AudioVerifier(
                weights_path=audio_w if audio_w.is_file() else None,
                max_offset_ms=float(self.config.get('audio_max_offset_ms', 50.0)),
                match_window_ms=float(self.config.get('audio_match_window_ms', 20.0)),
            )
            if self.config.get('use_audio_verifier', False)
            else None
        )
        context.info.update(backend=ball_backend, table_backend=table_backend,
                            event_method='temporal_vote_regularized_ballistics_v2',
                            geometry='trained_resnet18_fpn_table_roi',
                            pipeline='single_gpu_worker_depth_3', config=self.config)
        self.pending = deque()

    def reset(self, video_meta: VideoMeta) -> None:
        # Drain calls from a failed previous video before resetting model state.
        while self.pending:
            _, _, future = self.pending.popleft()
            try:
                future.result()
            except Exception:
                pass
        self.det.reset()
        self.observations = defaultdict(list)
        self.table_observations = []
        self.player_observations = {}
        self.table_images = []
        self.frame_cache = {}
        self.shot_detector = ShotBoundaryDetector()
        self.shot_cuts = []
        self.last_input_fid = -1

    def process_frame(self, frame_rgb: np.ndarray, frame_meta: dict) -> list[Landing]:
        if frame_rgb is None or frame_rgb.size == 0:
            return []
        fid = int(frame_meta['frame_id'])
        self.last_input_fid = fid
        if self.config.get('use_shot_cut_reset', True):
            last_tbox = self.table_observations[-1][1] if self.table_observations else None
            if self.shot_detector.update(fid, frame_rgb, last_tbox):
                self.shot_cuts.append(fid)
        inp = self.det.build_input(frame_rgb)
        self.pending.append(('ball', fid, self.worker.submit(self.det.infer_candidates, inp)))
        if fid % int(self.config['table_interval']) == 0:
            table_inp = self.table.prepare(frame_rgb)
            self.pending.append(('table', fid, self.worker.submit(self.table.detect, table_inp)))
        if self.config.get('use_player_context', False) and self.player_det.available and self.player_det.should_run(fid):
            dets = self.player_det.detect_frame(frame_rgb, src_wh=(frame_meta.get('width'), frame_meta.get('height')))
            if dets:
                self.player_observations[fid] = dets
        if self.patch_verifier is not None and self.patch_verifier.available:
            self.frame_cache[fid] = frame_rgb.copy()
        if fid <= 60 and fid % 10 == 0:
            self.table_images.append(cv2.resize(frame_rgb, (480, 270)))
        while len(self.pending) >= 3:
            self._collect_one()
        return []

    def _collect_one(self):
        kind, fid, future = self.pending.popleft()
        value = future.result()
        if kind == 'table':
            self.table_observations.append((fid, value))
        else:
            for channel, candidates in enumerate(value):
                self.observations[fid - 2 + channel].append((channel, candidates))

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        if self.last_input_fid >= 0:
            # Each real frame receives all three overlapping network outputs.
            for offset in (1, 2):
                inp = self.det.build_flush_input()
                self.pending.append(('ball', self.last_input_fid + offset,
                                     self.worker.submit(self.det.infer_candidates, inp)))
        while self.pending:
            self._collect_one()
        if self.config.get('use_viterbi_trajectory', False):
            points = reconstruct_viterbi_trajectory(self.observations, video_meta.n_frames, self.config)
        else:
            points = vote_trajectory(self.observations, video_meta.n_frames)
        initial = [b for f, b in self.table_observations if f <= 60 and b is not None]
        box = np.median(initial, axis=0) if initial else None
        polygon = refine_polygon(self.table_images, box)
        audio_track = None
        if self.audio_verifier is not None and getattr(video_meta, 'path', ''):
            vp = Path(self.input_dir) / str(video_meta.path)
            audio_track = try_extract_audio_from_video(vp)
        frame_provider = self.frame_cache.get if self.frame_cache else None
        shot_intervals = (
            split_by_shot_boundaries(video_meta.n_frames, self.shot_cuts)
            if (self.config.get('use_shot_cut_reset', True) and self.shot_cuts)
            else [(0, max(1, int(video_meta.n_frames)))]
        )
        events = []
        for s0, s1 in shot_intervals:
            sub_pts = [p for p in points if s0 <= p.frame_id < s1]
            if not sub_pts:
                continue
            sub_ev = safe_call_infer_events(
                infer_events, sub_pts, 1920, 1080, video_meta.n_frames,
                self.table_observations, polygon, box, self.config,
                fps=float(getattr(video_meta, 'fps', 25.0)),
                player_observations=self.player_observations or None,
                patch_verifier=self.patch_verifier,
                frame_provider=frame_provider,
                audio_verifier=self.audio_verifier,
                audio_track=audio_track,
            )
            events.extend(sub_ev)
        raw_result = [Landing(e.frame_id, float(e.x * video_meta.width / 1920),
                              float(e.y * video_meta.height / 1080)) for e in events]
        result = sanitize_and_dedup_events(raw_result, video_meta.width,
                                           video_meta.height, video_meta.n_frames)
        self.observations.clear()
        self.table_images.clear()
        self.player_observations.clear()
        self.frame_cache.clear()
        return result
