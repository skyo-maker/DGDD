"""NB27: Controlled short-gap (hard-capped <= 5 frames) trajectory inpainting with variance weighting."""
from __future__ import annotations

from math import hypot
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .trajectory_viterbi import BallPoint

MAX_INPAINT_GAP = 5  # Hard cap: never synthesize >5 frames (prevents TrackNetV3 long-gap artifacts)


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)


class TrajectoryInpaintNet(nn.Module):
    """NB27: Lightweight 1D U-Net predicting `(dx, dy)` residual + log-variance `log_var` over local window."""

    def __init__(self, in_ch: int = 4, hidden: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.enc1 = ResBlock1D(hidden, dilation=1)
        self.down = nn.Conv1d(hidden, hidden * 2, kernel_size=3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(ResBlock1D(hidden * 2, dilation=1), ResBlock1D(hidden * 2, dilation=2))
        self.up = nn.ConvTranspose1d(hidden * 2, hidden, kernel_size=4, stride=2, padding=1)
        self.dec1 = ResBlock1D(hidden, dilation=1)
        self.xy_head = nn.Conv1d(hidden, 2, kernel_size=1)
        self.logvar_head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 4, L) where L is even or padded (we align output length to L)
        orig_len = x.shape[-1]
        pad_r = orig_len % 2
        xp = F.pad(x, (0, pad_r)) if pad_r else x
        e = self.enc1(self.stem(xp))
        b = self.bottleneck(F.gelu(self.down(e)))
        u = F.gelu(self.up(b))
        if u.shape[-1] != e.shape[-1]:
            u = F.interpolate(u, size=e.shape[-1], mode="linear", align_corners=False)
        d = self.dec1(e + u)
        xy = self.xy_head(d)[..., :orig_len]
        log_var = torch.clamp(self.logvar_head(d)[..., :orig_len], -4.0, 6.0)
        return xy, log_var


def _fit_side_parabola(pts_arr: np.ndarray, t_ref: float, gravity: float) -> tuple[np.ndarray, float]:
    """Fit local constant-gravity parabola x=a+vx*dt, y=b+vy*dt+g*dt^2 around t_ref."""
    dt = pts_arr[:, 0] - t_ref
    if len(pts_arr) >= 2:
        design = np.column_stack([np.ones_like(dt), dt])
        y_adj = pts_arr[:, 1:3].copy()
        y_adj[:, 1] -= gravity * dt * dt
        try:
            coef = np.linalg.lstsq(design, y_adj, rcond=None)[0]
            pos = coef[0]
            vel = coef[1]
            res = design @ coef - y_adj
            rmse = float(np.sqrt(np.mean(res * res)))
            return np.array([pos[0], pos[1], vel[0], vel[1]], dtype=float), rmse
        except np.linalg.LinAlgError:
            pass
    return np.array([pts_arr[0, 1], pts_arr[0, 2], 0.0, 0.0], dtype=float), 2.0


def load_inpaint_model(weights_path: str | Path | None) -> TrajectoryInpaintNet | None:
    if weights_path is None:
        return None
    wp = Path(weights_path)
    if not wp.is_file():
        return None
    ckpt = torch.load(str(wp), map_location="cpu", weights_only=False)
    model = TrajectoryInpaintNet()
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def build_inpaint_window_tensor(
    pts_arr: np.ndarray,
    start_f: int,
    win_len: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Build normalized `(4, win_len)` input + baseline linear anchor `[dx_base, dy_base]`."""
    frames = np.arange(start_f, start_f + win_len, dtype=int)
    valid = np.zeros(win_len, dtype=np.float32)
    obs_xy = np.full((win_len, 2), np.nan, dtype=np.float32)
    f_to_xy = {int(round(r[0])): (float(r[1]), float(r[2])) for r in pts_arr}
    for i, f in enumerate(frames):
        if int(f) in f_to_xy:
            valid[i] = 1.0
            obs_xy[i, 0], obs_xy[i, 1] = f_to_xy[int(f)]

    idx_valid = np.flatnonzero(valid > 0.5)
    if len(idx_valid) < 2:
        raise ValueError("Need at least 2 valid frames in inpaint window.")
    anchor_x = float(np.mean(obs_xy[idx_valid, 0]))
    anchor_y = float(np.mean(obs_xy[idx_valid, 1]))

    lin_x = np.interp(np.arange(win_len, dtype=np.float32), idx_valid.astype(np.float32), obs_xy[idx_valid, 0])
    lin_y = np.interp(np.arange(win_len, dtype=np.float32), idx_valid.astype(np.float32), obs_xy[idx_valid, 1])
    lin_xy = np.stack([lin_x, lin_y], axis=-1).astype(np.float32)

    x_in = np.zeros((4, win_len), dtype=np.float32)
    x_in[0] = np.where(valid > 0.5, (obs_xy[:, 0] - anchor_x) / 100.0, (lin_x - anchor_x) / 100.0)
    x_in[1] = np.where(valid > 0.5, (obs_xy[:, 1] - anchor_y) / 100.0, (lin_y - anchor_y) / 100.0)
    x_in[2] = valid
    x_in[3] = np.linspace(-1.0, 1.0, win_len, dtype=np.float32)
    return x_in, lin_xy, valid, anchor_x, anchor_y


@torch.inference_mode()
def physics_inpaint_short_gaps(
    points: Sequence[BallPoint],
    n_frames: int,
    max_gap: int = MAX_INPAINT_GAP,
    gravity: float = 1.5,
    min_conf: float = 0.65,
    max_chord_speed: float = 160.0,
    model: TrajectoryInpaintNet | None = None,
) -> list[BallPoint]:
    """NB27: Repair ONLY short occlusions (1 <= gap <= min(max_gap, 5) frames) with variance weighting.

    Wait: keeps original clean points untouched and inserts synthetic BallPoints ONLY inside valid
    flanked gaps of length 1..5 frames, weighted down by predicted uncertainty sigma_t^2.
    """
    eff_max_gap = max(1, min(int(max_gap), MAX_INPAINT_GAP))
    sorted_pts = sorted(points, key=lambda p: p.frame_id)
    if len(sorted_pts) < 4:
        return list(sorted_pts)

    pts_arr = np.asarray(
        [[float(p.frame_id), float(p.x), float(p.y), float(p.confidence)] for p in sorted_pts],
        dtype=float,
    )
    existing_fids = {int(round(p.frame_id)) for p in sorted_pts}
    inserted: list[BallPoint] = []

    for i in range(len(sorted_pts) - 1):
        p_l = sorted_pts[i]
        p_r = sorted_pts[i + 1]
        df = int(round(p_r.frame_id - p_l.frame_id))
        gap = df - 1
        if gap < 1 or gap > eff_max_gap:
            continue
        chord_spd = hypot(p_r.x - p_l.x, p_r.y - p_l.y) / max(1.0, float(df))
        if chord_spd > max_chord_speed:
            continue

        left_ctx = pts_arr[(pts_arr[:, 0] >= p_l.frame_id - 4.0) & (pts_arr[:, 0] <= p_l.frame_id)]
        right_ctx = pts_arr[(pts_arr[:, 0] >= p_r.frame_id) & (pts_arr[:, 0] <= p_r.frame_id + 4.0)]
        if len(left_ctx) < 2 or len(right_ctx) < 2:
            continue

        # Left and right ballistic extrapolators evaluated at exact integer frames inside the gap
        st_l, err_l = _fit_side_parabola(left_ctx, float(p_l.frame_id), gravity)
        st_r, err_r = _fit_side_parabola(right_ctx, float(p_r.frame_id), gravity)

        nn_preds = None
        nn_logvars = None
        if model is not None:
            mid_f = int(round(0.5 * (p_l.frame_id + p_r.frame_id)))
            start_f = max(0, mid_f - 8)
            try:
                x_in, lin_xy, _, anchor_x, anchor_y = build_inpaint_window_tensor(pts_arr, start_f, win_len=16)
                xy_out, lv_out = model(torch.from_numpy(x_in[None, ...]))
                xy_np = xy_out[0].cpu().numpy().T * 100.0
                lv_np = lv_out[0, 0].cpu().numpy()
                nn_preds = {start_f + k: (anchor_x + float(xy_np[k, 0]), anchor_y + float(xy_np[k, 1])) for k in range(16)}
                nn_logvars = {start_f + k: float(np.exp(lv_np[k])) for k in range(16)}
            except Exception:
                nn_preds = None

        for fid in range(int(p_l.frame_id) + 1, int(p_r.frame_id)):
            if not (0 <= fid < n_frames) or fid in existing_fids:
                continue
            dt_l = float(fid - p_l.frame_id)
            dt_r = float(fid - p_r.frame_id)  # negative
            w_r = dt_l / float(df)
            w_l = 1.0 - w_r

            pred_l_x = st_l[0] + st_l[2] * dt_l
            pred_l_y = st_l[1] + st_l[3] * dt_l + gravity * dt_l * dt_l
            pred_r_x = st_r[0] + st_r[2] * dt_r
            pred_r_y = st_r[1] + st_r[3] * dt_r + gravity * dt_r * dt_r

            # Check whether left & right parabolic extensions closely agree or represent an interior kink
            disagree = hypot(pred_l_x - pred_r_x, pred_l_y - pred_r_y)
            # Linear chord Hermite blend respects physical endpoints without overshooting bounces inside gap
            px_phys = w_l * pred_l_x + w_r * pred_r_x
            py_phys = w_l * pred_l_y + w_r * pred_r_y
            # Clip toward chord if left/right slopes diverge strongly (e.g. bounce happened in missing gap)
            if disagree > 24.0:
                chord_x = w_l * p_l.x + w_r * p_r.x
                chord_y = w_l * p_l.y + w_r * p_r.y
                # Take the more plausible upward/downward envelope blend anchored to chord
                px_phys = 0.55 * px_phys + 0.45 * chord_x
                py_phys = 0.55 * py_phys + 0.45 * chord_y

            sigma2 = (err_l * err_l + err_r * err_r) * 0.5 + 1.5 * min(dt_l, abs(dt_r)) + 0.12 * disagree
            if nn_preds is not None and fid in nn_preds and nn_logvars is not None:
                nx, ny = nn_preds[fid]
                px = 0.5 * px_phys + 0.5 * nx
                py = 0.5 * py_phys + 0.5 * ny
                sigma2 = 0.5 * sigma2 + 0.5 * nn_logvars[fid]
            else:
                px, py = px_phys, py_phys

            if not np.isfinite([px, py]).all():
                continue
            # Inverse-variance confidence bounded cleanly into [min_conf + 0.01, 0.88]
            base_c = min(p_l.confidence, p_r.confidence, 0.88)
            conf = float(np.clip(base_c / (1.0 + 0.015 * sigma2), min_conf + 0.01, 0.88))
            inserted.append(BallPoint(int(fid), float(px), float(py), conf))

    merged = sorted_pts + inserted
    merged.sort(key=lambda p: p.frame_id)
    return merged
