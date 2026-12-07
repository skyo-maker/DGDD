"""Video-only table tennis contact detection for the official Solution contract."""
from __future__ import annotations

import os

# NA01: Enforce strict offline execution before importing any ML libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from core.types import Landing, RunContext, VideoMeta
from .ball_detector import BallDetector
from .event_logic import infer_events, vote_trajectory
from .table_detector import AdaptiveTableScheduler, DynamicTableTracker, TableDetector, refine_polygon
from .trt_runtime import RingRoiBuffer, default_trt_cache_dir


class Solution:
    def prepare(self, context: RunContext) -> None:
        base = Path(__file__).resolve().parent
        self.config = json.loads((base / 'configs' / 'inference.json').read_text(encoding='utf8'))
        from core.trt import load_or_build
        # NA02: Migrate trt_cache out of context.output_dir into /tmp for :ro compatibility.
        cache = default_trt_cache_dir('fp32')
        ball, ball_backend = load_or_build(base / 'weights' / 'ball.onnx', cache,
                                          input_name='input', shape=(1, 9, 288, 512), fp16=False, log=print)
        table, table_backend = load_or_build(base / 'weights' / 'table.onnx', cache,
                                            input_name='input', shape=(1, 3, 192, 320), fp16=False, log=print)
        self.det = BallDetector(ball.infer, base / 'weights' / 'ball.onnx')
        self.table = TableDetector(table.infer)
        self.table_tracker = DynamicTableTracker()
        self.table_scheduler = AdaptiveTableScheduler(
            static_interval=int(self.config.get('table_interval', 10)),
            dynamic_interval=2,
        )
        self.roi_buffer = RingRoiBuffer(capacity=128, roi_size=192)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='vision')
        dummy = np.zeros((288, 512, 3), np.uint8)
        self.worker.submit(self.det.infer_candidates, self.det.build_input(dummy)).result()
        self.worker.submit(self.table.detect, self.table.prepare(dummy)).result()
        context.info.update(backend=ball_backend, table_backend=table_backend,
                            event_method='temporal_vote_regularized_ballistics_v2',
                            geometry='trained_resnet18_fpn_table_roi',
                            pipeline='single_gpu_worker_depth_3_tmp_cache', config=self.config)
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
        self.table_tracker.reset()
        self.table_scheduler.reset()
        self.roi_buffer.clear()
        self.observations = defaultdict(list)
        self.table_observations = []
        self.table_images = []
        self.last_input_fid = -1

    def process_frame(self, frame_rgb: np.ndarray, frame_meta: dict) -> list[Landing]:
        fid = int(frame_meta['frame_id'])
        self.last_input_fid = fid
        inp = self.det.build_input(frame_rgb)
        self.pending.append(('ball', fid, self.worker.submit(self.det.infer_candidates, inp)))
        if self.table_scheduler.should_run(fid):
            table_inp = self.table.prepare(frame_rgb)
            self.pending.append(('table', fid, self.worker.submit(self.table.detect, table_inp)))
        if fid <= 60 and fid % 10 == 0:
            self.table_images.append(cv2.resize(frame_rgb, (480, 270)))
        while len(self.pending) >= 3:
            self._collect_one()
        return []

    def _collect_one(self):
        kind, fid, future = self.pending.popleft()
        value = future.result()
        if kind == 'table':
            self.table_scheduler.observe(value)
            smoothed = self.table_tracker.update(fid, value)
            self.table_observations.append((fid, smoothed))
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
        points = vote_trajectory(self.observations, video_meta.n_frames)
        # NA17: Support dynamic camera by falling back to all valid observations if initial <=60 empty.
        initial = [b for f, b in self.table_observations if f <= 60 and b is not None]
        if not initial:
            initial = [b for _, b in self.table_observations if b is not None]
        box = np.median(initial, axis=0) if initial else None
        polygon = refine_polygon(self.table_images, box)
        events = infer_events(points, 1920, 1080, video_meta.n_frames,
                              self.table_observations, polygon, box, self.config)
        result = [Landing(e.frame_id, float(e.x * video_meta.width / 1920),
                          float(e.y * video_meta.height / 1080)) for e in events]
        self.observations.clear()
        self.table_images.clear()
        self.roi_buffer.clear()
        return result
