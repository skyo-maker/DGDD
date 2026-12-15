"""Video-only table tennis contact detection for the official Solution contract."""
from __future__ import annotations
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
import cv2
import numpy as np
from core.types import Landing, RunContext, VideoMeta
from .ball_detector import BallDetector
from .event_logic import default_config, infer_events, sanitize_events
from .trajectory import vote_trajectory
from .shot_boundary import ShotBoundaryDetector
from .table_detector import TableDetector, refine_polygon


class Solution:
    def prepare(self, context: RunContext) -> None:
        base = Path(__file__).resolve().parent
        self.config = default_config().copy()
        from core.trt import load_or_build
        # The official loader adds TRT version, GPU name and model content hash.
        cache = Path(gettempdir()) / 'dgdd_pingpang' / 'trt_cache' / 'fp32'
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
        context.info.update(backend=ball_backend, table_backend=table_backend,
                            event_method='shot_local_adaptive_ballistics_v3',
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
        self.meta = video_meta
        self.events = []
        self.shot_detector = ShotBoundaryDetector()
        self._start_shot(0)

    def _start_shot(self, first_frame):
        self.shot_start = first_frame
        self.det.reset()
        self.observations = defaultdict(list)
        self.table_observations = []
        self.table_images = []
        self.last_input_fid = -1

    def process_frame(self, frame_rgb: np.ndarray, frame_meta: dict) -> list[Landing]:
        native_fid = int(frame_meta['frame_id'])
        if self.config['use_shot_cut_reset'] and self.shot_detector.update(frame_rgb):
            self.events.extend(self._finish_shot())
            self._start_shot(native_fid)
        fid = native_fid - self.shot_start
        self.last_input_fid = fid
        inp = self.det.build_input(frame_rgb)
        self.pending.append(('ball', fid, self.worker.submit(self.det.infer_candidates, inp)))
        if fid % int(self.config['table_interval']) == 0:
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
            self.table_observations.append((fid, value))
        else:
            for channel, candidates in enumerate(value):
                self.observations[fid - 2 + channel].append((channel, candidates))

    def _finish_shot(self) -> list[Landing]:
        video_meta = self.meta
        if self.last_input_fid >= 0:
            # Each real frame receives all three overlapping network outputs.
            for offset in (1, 2):
                inp = self.det.build_flush_input()
                self.pending.append(('ball', self.last_input_fid + offset,
                                     self.worker.submit(self.det.infer_candidates, inp)))
        while self.pending:
            self._collect_one()
        n_frames = min(self.last_input_fid + 1, video_meta.n_frames - self.shot_start)
        points = vote_trajectory(self.observations, n_frames)
        initial = [b for f, b in self.table_observations if f <= 60 and b is not None]
        box = np.median(initial, axis=0) if initial else None
        polygon = refine_polygon(self.table_images, box)
        events = infer_events(points, 1920, 1080, n_frames,
                              self.table_observations, polygon, box, self.config, fps=video_meta.fps)
        result = [Landing(self.shot_start + e.frame_id, float(e.x * video_meta.width / 1920),
                          float(e.y * video_meta.height / 1080)) for e in events]
        self.observations.clear()
        self.table_images.clear()
        return result

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        self.events.extend(self._finish_shot())
        return sanitize_events(self.events, video_meta.width, video_meta.height, video_meta.n_frames)
