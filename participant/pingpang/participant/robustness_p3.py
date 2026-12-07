"""NB36-NB41 & NB44: Specular glare gating, doubles adaptation, shot-cut reset, Model Soup SWA,
sub-frame contact alignment, 10k-frame dead-ball chunking, deterministic seed lock, and Fail-Safe net."""
from __future__ import annotations

from dataclasses import dataclass
import os
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from core.types import Landing

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore


def lock_deterministic_seeds(seed: int = 42) -> None:
    """NB44: Lock Python, NumPy, and PyTorch PRNG seeds for byte-reproducible outputs."""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_glare_hotzone_map(
    frames_rgb: Sequence[np.ndarray],
    table_polygon: np.ndarray | None = None,
    table_box: Sequence[float] | None = None,
    luma_thresh: float = 0.90,
    max_chroma: float = 0.14,
    min_freq: float = 0.45,
) -> np.ndarray:
    """NB36: Compute binary float32 glare hot-zone mask `(H, W)` on persistent overexposed table spots."""
    if not frames_rgb:
        return np.zeros((0, 0), dtype=np.float32)
    h, w = frames_rgb[0].shape[:2]
    acc = np.zeros((h, w), dtype=np.float32)
    valid_cnt = 0
    for fr in frames_rgb:
        if fr is None or fr.shape[:2] != (h, w):
            continue
        arr = fr.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        cmax = arr.max(axis=-1)
        cmin = arr.min(axis=-1)
        chroma = cmax - cmin
        luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        glare_px = (luma >= luma_thresh) & (chroma <= max_chroma)
        acc += glare_px.astype(np.float32)
        valid_cnt += 1
    if valid_cnt == 0:
        return np.zeros((h, w), dtype=np.float32)

    freq = acc / float(valid_cnt)
    mask = (freq >= min_freq).astype(np.float32)

    # Restrict glare hot-zones strictly to table surface if polygon/box is supplied
    if table_polygon is not None and len(table_polygon) >= 3:
        sx = float(w) / 1920.0
        sy = float(h) / 1080.0
        poly = np.asarray(table_polygon, dtype=np.float32).reshape(-1, 2).copy()
        poly[:, 0] *= sx
        poly[:, 1] *= sy
        tmask = np.zeros((h, w), dtype=np.float32)
        if cv2 is not None and hasattr(cv2, "fillPoly"):
            cv2.fillPoly(tmask, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], 1.0)
        else:
            yy, xx = np.mgrid[0:h, 0:w]
            inside = np.zeros((h, w), dtype=bool)
            n = len(poly)
            for i in range(n):
                x1, y1 = float(poly[i, 0]), float(poly[i, 1])
                x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
                cond = (y1 > yy) != (y2 > yy)
                x_int = (x2 - x1) * (yy - y1) / ((y2 - y1) + 1e-9) + x1
                inside ^= cond & (xx < x_int)
            tmask[inside] = 1.0
        mask *= tmask
    elif table_box is not None:
        sx = float(w) / 1920.0
        sy = float(h) / 1080.0
        bx1 = max(0, int(np.floor(float(table_box[0]) * sx)))
        by1 = max(0, int(np.floor(float(table_box[1]) * sy)))
        bx2 = min(w, int(np.ceil(float(table_box[2]) * sx)))
        by2 = min(h, int(np.ceil(float(table_box[3]) * sy)))
        tmask = np.zeros((h, w), dtype=np.float32)
        if bx2 > bx1 and by2 > by1:
            tmask[by1:by2, bx1:bx2] = 1.0
        mask *= tmask
    return mask


def is_in_glare_hotzone(x_1080: float, y_1080: float, glare_mask: np.ndarray | None, radius: int = 3) -> bool:
    """Check whether canonical 1080p point `(x, y)` sits inside an overexposed table glare patch."""
    if glare_mask is None or glare_mask.size == 0:
        return False
    h, w = glare_mask.shape[:2]
    px = int(round(float(x_1080) * w / 1920.0))
    py = int(round(float(y_1080) * h / 1080.0))
    if not (0 <= px < w and 0 <= py < h):
        return False
    y0, y1 = max(0, py - radius), min(h, py + radius + 1)
    x0, x1 = max(0, px - radius), min(w, px + radius + 1)
    return bool(np.any(glare_mask[y0:y1, x0:x1] > 0.5))


def glare_gate_points(
    pts: np.ndarray,
    glare_mask: np.ndarray | None,
    min_glare_conf: float = 0.80,
) -> np.ndarray:
    """NB36: Inside glare hot-zones, drop low-confidence or isolated non-moving bright glare blobs."""
    if glare_mask is None or glare_mask.size == 0 or len(pts) == 0:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    for i, row in enumerate(pts):
        if is_in_glare_hotzone(float(row[1]), float(row[2]), glare_mask):
            if float(row[3]) < min_glare_conf:
                keep[i] = False
                continue
            # Also suppress isolated motionless spots inside glare when adjacent frames don't move smoothly
            prev_same = (i > 0 and abs(pts[i - 1, 1] - row[1]) < 4.0 and abs(pts[i - 1, 2] - row[2]) < 4.0)
            next_same = (i + 1 < len(pts) and abs(pts[i + 1, 1] - row[1]) < 4.0 and abs(pts[i + 1, 2] - row[2]) < 4.0)
            if prev_same and next_same:
                keep[i] = False
    return pts[keep]


def adapt_doubles_config(
    player_observations: Mapping[int, Sequence[Any]] | Sequence[tuple[int, Sequence[Any]]] | None,
    cfg: dict,
) -> tuple[dict, bool]:
    """NB37: Auto-detect 4-player doubles clips and safely widen occlusion span without altering singles."""
    if not player_observations:
        return cfg, False
    items = player_observations.values() if isinstance(player_observations, Mapping) else (dets for _, dets in player_observations)
    multi_player_frames = 0
    for dets in items:
        p_cnt = sum(1 for d in dets if getattr(d, "label", "player") in ("player", "person", "0", ""))
        if p_cnt >= 3:
            multi_player_frames += 1
            if multi_player_frames >= 3:
                out = dict(cfg)
                out["max_players"] = max(4, int(cfg.get("max_players", 4)))
                out["player_max_interp_gap"] = max(8, int(cfg.get("player_max_interp_gap", 6)))
                out["max_side_span"] = min(4.2, float(cfg.get("max_side_span", 3.5)) + 0.5)
                out["k_side_max"] = max(2, int(cfg.get("k_side_max", 2)))
                return out, True
    return cfg, False


@dataclass(frozen=True)
class ShotCutEvent:
    frame_id: int
    hist_l1: float
    mad: float
    table_jump_px: float


class ShotBoundaryDetector:
    """NB38: Lightweight histogram + MAD + table-geometry jump broadcast shot/replay boundary detector."""

    def __init__(
        self,
        hist_thresh: float = 0.42,
        mad_thresh: float = 0.22,
        table_jump_thresh: float = 140.0,
        transnet_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    ):
        self.hist_thresh = float(hist_thresh)
        self.mad_thresh = float(mad_thresh)
        self.table_jump_thresh = float(table_jump_thresh)
        self.transnet_fn = transnet_fn
        self.reset()

    def reset(self) -> None:
        self._prev_thumb: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self._prev_tbox: np.ndarray | None = None
        self.cuts: list[ShotCutEvent] = []

    @staticmethod
    def _downsample_luma(frame_rgb: np.ndarray) -> np.ndarray:
        arr = frame_rgb.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        # Strided downsample to approx 48x27 (zero cv2 dependency)
        h, w = gray.shape
        sh = max(1, h // 27)
        sw = max(1, w // 48)
        return gray[::sh, ::sw][:27, :48].copy()

    def update(
        self,
        frame_id: int,
        frame_rgb: np.ndarray | None,
        table_box: Sequence[float] | None = None,
    ) -> bool:
        """Check whether `frame_id` starts a hard shot cut / replay transition."""
        is_cut = False
        hist_l1 = 0.0
        mad = 0.0
        t_jump = 0.0

        if frame_rgb is not None and frame_rgb.size > 0:
            thumb = self._downsample_luma(frame_rgb)
            hist, _ = np.histogram(thumb, bins=32, range=(0.0, 1.0))
            hist = hist.astype(np.float32) / max(1.0, float(hist.sum()))
            if self._prev_thumb is not None and self._prev_hist is not None and thumb.shape == self._prev_thumb.shape:
                hist_l1 = float(np.sum(np.abs(hist - self._prev_hist)))
                mad = float(np.mean(np.abs(thumb - self._prev_thumb)))
                if hist_l1 >= self.hist_thresh and mad >= self.mad_thresh:
                    is_cut = True
                if not is_cut and self.transnet_fn is not None:
                    try:
                        if float(self.transnet_fn(self._prev_thumb, thumb)) >= 0.5:
                            is_cut = True
                    except Exception:
                        pass
            self._prev_thumb = thumb
            self._prev_hist = hist

        if table_box is not None:
            tb = np.asarray(table_box, dtype=np.float32)
            if self._prev_tbox is not None and np.isfinite(tb).all() and np.isfinite(self._prev_tbox).all():
                c_prev = 0.5 * (self._prev_tbox[:2] + self._prev_tbox[2:4])
                c_cur = 0.5 * (tb[:2] + tb[2:4])
                t_jump = float(np.hypot(c_cur[0] - c_prev[0], c_cur[1] - c_prev[1]))
                if t_jump >= self.table_jump_thresh:
                    is_cut = True
            self._prev_tbox = tb

        if is_cut:
            self.cuts.append(ShotCutEvent(int(frame_id), hist_l1, mad, t_jump))
        return is_cut


def split_by_shot_boundaries(n_frames: int, cut_frames: Sequence[int], min_shot_len: int = 5) -> list[tuple[int, int]]:
    """Convert shot-cut frame indices into half-open shot intervals `[start, end)`."""
    if n_frames <= 0:
        return []
    bounds = sorted({int(c) for c in cut_frames if 0 < int(c) < n_frames})
    intervals: list[tuple[int, int]] = []
    cur = 0
    for b in bounds:
        if b - cur >= min_shot_len:
            intervals.append((cur, b))
            cur = b
    if n_frames - cur >= 1:
        intervals.append((cur, n_frames))
    return intervals if intervals else [(0, n_frames)]


def average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """NB39: Zero-inference-cost 5-Fold Model Soup / SWA weight averaging for PyTorch modules."""
    if not state_dicts:
        raise ValueError("Need at least one state_dict to average.")
    if len(state_dicts) == 1:
        return {k: v.clone() for k, v in state_dicts[0].items()}

    if weights is None:
        w = np.full(len(state_dicts), 1.0 / float(len(state_dicts)), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(1e-12, float(np.sum(w)))

    keys = list(state_dicts[0].keys())
    averaged: dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = state_dicts[0][k]
        if torch.is_floating_point(t0):
            acc = torch.zeros_like(t0, dtype=torch.float64)
            for wi, sd in zip(w, state_dicts):
                acc += float(wi) * sd[k].to(dtype=torch.float64)
            averaged[k] = acc.to(dtype=t0.dtype)
        else:
            # Non-float buffers (e.g. BatchNorm num_batches_tracked)
            averaged[k] = t0.clone()
    return averaged


def apply_contact_spatial_alignment(
    x: float,
    y: float,
    vx: float,
    vy: float,
    dx: float,
    dy: float,
    t_contact_nat: float,
    fid: int,
    mode: str = "contact",
    offset_dx: float = 0.0,
    offset_dy: float = 0.0,
) -> tuple[float, float]:
    """NB40: Align predicted spatial coordinates between exact `p(t_contact)` and integer `fid`."""
    m = str(mode or "contact").lower()
    if m == "quantized_frame":
        dt = float(fid) - float(t_contact_nat)
        vx_use = vx if dt < 0.0 else (vx + dx)
        vy_use = vy if dt < 0.0 else (vy + dy)
        return float(x + vx_use * dt + offset_dx), float(y + vy_use * dt + offset_dy)
    if m == "blend":
        dt = float(fid) - float(t_contact_nat)
        vx_use = vx if dt < 0.0 else (vx + dx)
        vy_use = vy if dt < 0.0 else (vy + dy)
        return float(x + 0.5 * vx_use * dt + offset_dx), float(y + 0.5 * vy_use * dt + offset_dy)
    return float(x + offset_dx), float(y + offset_dy)


def split_dead_ball_chunks(
    pts: np.ndarray,
    max_gap_frames: float = 20.0,
    min_chunk_len: int = 4,
) -> list[np.ndarray]:
    """NB41: Split long multi-rally tracks on dead-ball gaps > max_gap_frames for O(N) bounded RAM."""
    if len(pts) < min_chunk_len:
        return []
    diffs = np.diff(pts[:, 0])
    breaks = np.flatnonzero(diffs > float(max_gap_frames)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(pts)]))
    chunks = []
    for s, e in zip(starts, ends):
        if (e - s) >= min_chunk_len:
            chunks.append(pts[s:e])
    return chunks


def safe_call_infer_events(infer_fn: Callable[..., list[Landing]], *args: Any, **kwargs: Any) -> list[Landing]:
    """NB44: Full Fail-Safe wrapper ensuring empty, NaN, short, or degenerate inputs return legal Landings."""
    try:
        res = infer_fn(*args, **kwargs)
        if not isinstance(res, (list, tuple)):
            return []
        return [e for e in res if isinstance(e, Landing) and np.isfinite([e.frame_id, e.x, e.y]).all()]
    except Exception:
        return []
