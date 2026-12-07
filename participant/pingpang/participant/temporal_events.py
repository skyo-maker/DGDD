"""NB28: 72-dim multimodal EventNet (continuous cosine zero-crossing) + T-DEED/SGP-Mixer sequence heads
with optional 3D hot-plug feature slots."""
from __future__ import annotations

from math import hypot
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .player_context import PlayerProfile, PlayerTrackPoint, extract_player_context_features
from .rally_grammar import _signed_poly_dist, assign_table_half

SEQ_FEAT_DIM = 72


def extract_frame_sequence_features(
    points: Sequence[Any],
    n_frames: int,
    table_observations: Sequence[tuple[int, Any]] | None = None,
    polygon: np.ndarray | None = None,
    player_tracks: dict[int, list[PlayerTrackPoint]] | None = None,
    player_profiles: dict[int, PlayerProfile] | None = None,
    features_3d: np.ndarray | None = None,
    width: float = 1920.0,
    height: float = 1080.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract dense `(n_frames, 72)` float32 tensor in 1080p coordinates + `(xy, valid)` arrays."""
    t_len = max(1, int(n_frames))
    feats = np.zeros((t_len, SEQ_FEAT_DIM), dtype=np.float32)
    xy = np.zeros((t_len, 2), dtype=np.float32)
    conf = np.zeros(t_len, dtype=np.float32)
    valid = np.zeros(t_len, dtype=np.float32)

    sx = 1920.0 / max(1.0, float(width))
    sy = 1080.0 / max(1.0, float(height))
    for p in points:
        fid = int(getattr(p, "frame_id", p[0] if isinstance(p, (tuple, list)) else -1))
        if 0 <= fid < t_len:
            px = float(getattr(p, "x", p[1] if isinstance(p, (tuple, list)) else 0.0)) * sx
            py = float(getattr(p, "y", p[2] if isinstance(p, (tuple, list)) else 0.0)) * sy
            pc = float(getattr(p, "confidence", p[3] if isinstance(p, (tuple, list)) else 1.0))
            if np.isfinite([px, py, pc]).all() and pc > conf[fid]:
                xy[fid, 0] = px
                xy[fid, 1] = py
                conf[fid] = pc
                valid[fid] = 1.0

    # Interpolate gaps <= 5 for kinematic derivatives (while retaining valid mask)
    obs_idx = np.flatnonzero(valid > 0.5)
    xy_dense = xy.copy()
    if len(obs_idx) >= 2:
        xy_dense[:, 0] = np.interp(np.arange(t_len), obs_idx, xy[obs_idx, 0])
        xy_dense[:, 1] = np.interp(np.arange(t_len), obs_idx, xy[obs_idx, 1])

    # Median / nearest table box per frame
    tboxes = np.zeros((t_len, 4), dtype=np.float32)
    t_valid = np.zeros(t_len, dtype=np.float32)
    if table_observations:
        raw_tb = [(int(f), np.asarray(b, dtype=np.float32)) for f, b in table_observations if b is not None]
        if raw_tb:
            raw_tb.sort(key=lambda r: r[0])
            tb_f = np.asarray([r[0] for r in raw_tb], dtype=float)
            tb_b = np.vstack([r[1] for r in raw_tb])
            for k in range(4):
                tboxes[:, k] = np.interp(np.arange(t_len, dtype=float), tb_f, tb_b[:, k])
            t_valid[:] = 1.0

    # Channels 0..29: 2D ball kinematics & multi-scale velocity/acceleration proxies
    feats[:, 0] = xy_dense[:, 0] / 1920.0
    feats[:, 1] = xy_dense[:, 1] / 1080.0
    feats[:, 2] = conf
    feats[:, 3] = valid

    col = 4
    for step in (1, 2, 3):
        vf_x = np.zeros(t_len, dtype=np.float32)
        vf_y = np.zeros(t_len, dtype=np.float32)
        vb_x = np.zeros(t_len, dtype=np.float32)
        vb_y = np.zeros(t_len, dtype=np.float32)
        if t_len > step:
            vf_x[:-step] = (xy_dense[step:, 0] - xy_dense[:-step, 0]) / float(step)
            vf_y[:-step] = (xy_dense[step:, 1] - xy_dense[:-step, 1]) / float(step)
            vb_x[step:] = (xy_dense[step:, 0] - xy_dense[:-step, 0]) / float(step)
            vb_y[step:] = (xy_dense[step:, 1] - xy_dense[:-step, 1]) / float(step)
        dv_x = vf_x - vb_x
        dv_y = vf_y - vb_y
        feats[:, col] = np.clip(vb_x / 40.0, -3.0, 3.0)
        feats[:, col + 1] = np.clip(vb_y / 40.0, -3.0, 3.0)
        feats[:, col + 2] = np.clip(vf_x / 40.0, -3.0, 3.0)
        feats[:, col + 3] = np.clip(vf_y / 40.0, -3.0, 3.0)
        feats[:, col + 4] = np.clip(dv_x / 40.0, -3.0, 3.0)
        feats[:, col + 5] = np.clip(-dv_y / 40.0, -3.0, 3.0)  # upward bounce jump
        col += 6  # col reaches 22

    # Additional kinematic descriptors (22..29)
    vb_x1 = np.zeros(t_len, dtype=np.float32)
    vb_y1 = np.zeros(t_len, dtype=np.float32)
    vf_x1 = np.zeros(t_len, dtype=np.float32)
    vf_y1 = np.zeros(t_len, dtype=np.float32)
    if t_len > 1:
        vb_x1[1:] = xy_dense[1:, 0] - xy_dense[:-1, 0]
        vb_y1[1:] = xy_dense[1:, 1] - xy_dense[:-1, 1]
        vf_x1[:-1] = xy_dense[1:, 0] - xy_dense[:-1, 0]
        vf_y1[:-1] = xy_dense[1:, 1] - xy_dense[:-1, 1]
    spd_in = np.hypot(vb_x1, vb_y1)
    spd_out = np.hypot(vf_x1, vf_y1)
    dot = vb_x1 * vf_x1 + vb_y1 * vf_y1
    cross = vb_x1 * vf_y1 - vb_y1 * vf_x1
    denom = np.maximum(1.0, spd_in * spd_out)
    feats[:, 22] = np.clip(spd_in / 50.0, 0.0, 3.0)
    feats[:, 23] = np.clip(spd_out / 50.0, 0.0, 3.0)
    feats[:, 24] = np.clip(dot / denom, -1.0, 1.0)
    feats[:, 25] = np.clip(cross / denom, -1.0, 1.0)
    feats[:, 26] = ((vb_y1 > 0.5) & (vf_y1 < -0.5)).astype(np.float32)  # y downward->upward flip
    feats[:, 27] = ((vb_x1 * vf_x1) < -2.0).astype(np.float32)  # x reversal (hit proxy)
    feats[:, 28] = np.clip((spd_out - spd_in) / 30.0, -3.0, 3.0)
    feats[:, 29] = np.clip(abs(vf_y1 - vb_y1) / (np.abs(vf_x1 - vb_x1) + 2.0), 0.0, 10.0) / 10.0

    # Channels 30..41: Vectorized table geometry & half-table context
    if np.any(t_valid > 0.5):
        x1 = tboxes[:, 0]
        y1 = tboxes[:, 1]
        x2 = tboxes[:, 2]
        y2 = tboxes[:, 3]
        tw = np.maximum(10.0, x2 - x1)
        th = np.maximum(10.0, y2 - y1)
        bx = xy_dense[:, 0]
        by = xy_dense[:, 1]
        feats[:, 30] = np.where(t_valid > 0.5, np.clip((bx - x1) / tw, -1.0, 2.0), bx / 1920.0)
        feats[:, 31] = np.where(t_valid > 0.5, np.clip((by - y1) / th, -1.0, 2.0), by / 1080.0)
        feats[:, 32] = ((t_valid > 0.5) & (bx >= x1) & (bx <= x2) & (by >= y1) & (by <= y2)).astype(np.float32)
        feats[:, 33] = np.where(t_valid > 0.5, tw / 1920.0, 0.0)
        feats[:, 34] = np.where(t_valid > 0.5, th / 1080.0, 0.0)
        feats[:, 35] = np.where(t_valid > 0.5, np.clip(tw / th, 0.2, 6.0) / 6.0, 0.0)
        split_x = (tw / th) >= 1.45
        mid_off = np.where(split_x, bx - 0.5 * (x1 + x2), by - 0.5 * (y1 + y2))
        half_span = np.where(split_x, 0.5 * tw, 0.5 * th)
        is_a = np.where(split_x, mid_off <= 0.0, mid_off >= 0.0)
        feats[:, 36] = np.where(t_valid > 0.5, np.where(is_a, 1.0, -1.0), 0.0)
        feats[:, 37] = np.where(t_valid > 0.5, np.clip(mid_off / np.maximum(10.0, half_span), -2.0, 2.0), 0.0)
        feats[:, 38] = np.where(t_valid > 0.5, (np.abs(mid_off) / np.maximum(10.0, half_span) <= 0.14).astype(np.float32), 0.0)
    else:
        feats[:, 30] = xy_dense[:, 0] / 1920.0
        feats[:, 31] = xy_dense[:, 1] / 1080.0

    if polygon is not None:
        for f in obs_idx:
            sd = _signed_poly_dist(polygon, float(xy_dense[f, 0]), float(xy_dense[f, 1]))
            feats[f, 39] = np.clip((sd or 0.0) / 100.0, -2.0, 2.0)
            feats[f, 40] = 1.0 if (sd is not None and sd >= -20.0) else 0.0
    feats[:, 41] = t_valid

    # Channels 42..53: Fast Per-Frame Player Context (NB08/21/22/23)
    if player_tracks:
        for f in range(t_len):
            pts_f = player_tracks.get(f, [])
            if not pts_f:
                continue
            feats[f, 52] = min(4.0, float(len(pts_f))) / 4.0
            feats[f, 53] = 1.0
            if valid[f] <= 0.5:
                continue
            bx, by = float(xy_dense[f, 0]), float(xy_dense[f, 1])
            min_wd = 9.9
            min_toss_d = 9.9
            min_rk_d = 9.9
            min_td = 9.9
            in_torso = 0.0
            for pt in pts_f:
                x1p, y1p, x2p, y2p = pt.bbox_xyxy
                ph = max(24.0, y2p - y1p)
                pw = max(12.0, x2p - x1p)
                dl = hypot(bx - pt.left_wrist[0], by - pt.left_wrist[1]) / ph
                dr = hypot(bx - pt.right_wrist[0], by - pt.right_wrist[1]) / ph
                prof = player_profiles.get(pt.track_id) if player_profiles else None
                dom_is_l = (prof is not None and prof.dominant_hand == "left")
                dom_w = pt.left_wrist if dom_is_l else pt.right_wrist
                toss_w = pt.right_wrist if dom_is_l else pt.left_wrist
                min_wd = min(min_wd, dl, dr)
                min_toss_d = min(min_toss_d, hypot(bx - toss_w[0], by - toss_w[1]) / ph)
                rk = pt.racket_center if pt.racket_center is not None else dom_w
                min_rk_d = min(min_rk_d, hypot(bx - rk[0], by - rk[1]) / ph)
                tx1, ty1 = x1p + 0.15 * pw, y1p + 0.12 * ph
                tx2, ty2 = x2p - 0.15 * pw, y1p + 0.72 * ph
                dx_t = max(0.0, tx1 - bx, bx - tx2)
                dy_t = max(0.0, ty1 - by, by - ty2)
                min_td = min(min_td, hypot(dx_t, dy_t) / ph)
                if tx1 <= bx <= tx2 and ty1 <= by <= ty2:
                    in_torso = 1.0
            rep_s = float(np.exp(-(max(1e-3, min_wd) ** 2) / (2.0 * 0.35 * 0.35)))
            feats[f, 42] = rep_s
            feats[f, 43] = min(3.0, min_wd) / 3.0
            feats[f, 45] = min(3.0, min_toss_d) / 3.0
            feats[f, 46] = min(3.0, min_rk_d) / 3.0
            feats[f, 48] = float(np.exp(-(min_rk_d ** 2) / 0.16))
            feats[f, 49] = min(3.0, min_td) / 3.0
            feats[f, 50] = in_torso

    # Channels 54..61: Temporal Density & Gap Structure
    last_obs = -10
    for f in range(t_len):
        if valid[f] > 0.5:
            last_obs = f
        feats[f, 54] = min(10.0, float(f - last_obs)) / 10.0
        lo5, hi5 = max(0, f - 2), min(t_len, f + 3)
        lo9, hi9 = max(0, f - 4), min(t_len, f + 5)
        feats[f, 56] = float(valid[lo5:hi5].mean())
        feats[f, 57] = float(valid[lo9:hi9].mean())
        feats[f, 58] = float(f) / max(1.0, float(t_len - 1))
        feats[f, 59] = 1.0 - valid[f]
    next_obs = t_len + 10
    for f in range(t_len - 1, -1, -1):
        if valid[f] > 0.5:
            next_obs = f
        feats[f, 55] = min(10.0, float(next_obs - f)) / 10.0
    feats[:, 60] = np.clip((feats[:, 54] + feats[:, 55]) * 0.5, 0.0, 1.0)
    feats[:, 61] = (valid > 0.5).astype(np.float32) * (feats[:, 56] >= 0.6).astype(np.float32)

    # Channels 62..71: Reserved 3D Hot-Plug Slots (zero-filled cleanly in 2D-only mode)
    if features_3d is not None:
        arr3d = np.asarray(features_3d, dtype=np.float32)
        n_copy_t = min(t_len, arr3d.shape[0])
        n_copy_c = min(10, arr3d.shape[1]) if arr3d.ndim == 2 else 0
        if n_copy_c > 0:
            feats[:n_copy_t, 62:62 + n_copy_c] = arr3d[:n_copy_t, :n_copy_c]

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats, xy_dense, valid


def _sinusoidal_pos_encoding(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-np.log(10000.0) / d_model))
    pe = torch.zeros(1, seq_len, d_model, device=device, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div[:pe[0, :, 1::2].shape[1]])
    return pe


class EventNetSequenceHead(nn.Module):
    """NB28-A: Dual-stage Transformer EventNet predicting frame logit & cosine zero-crossing phase."""

    def __init__(self, in_dim: int = SEQ_FEAT_DIM, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.logit_head = nn.Linear(d_model, 1)
        self.phase_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # x: (B, T, 72)
        h = self.proj(x) + _sinusoidal_pos_encoding(x.shape[1], self.proj[0].out_features, x.device)
        h = self.encoder(h, src_key_padding_mask=padding_mask)
        event_logits = self.logit_head(h).squeeze(-1)
        cos_phase = torch.tanh(self.phase_head(h).squeeze(-1))
        return {"event_logits": event_logits, "cos_phase": cos_phase}


class SGPMixerBlock(nn.Module):
    """SGP-Mixer temporal block combining dilated depthwise conv and gated channel projection."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.dw = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=channels)
        self.pw_gate = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.dw(self.norm1(x))
        u, v = self.pw_gate(h).chunk(2, dim=1)
        h = self.pw_out(u * torch.sigmoid(v))
        return x + h


class TDEEDSGPMixerHead(nn.Module):
    """NB28-B: T-DEED / SGP-Mixer sequence head predicting frame event logit + bounded dt offset."""

    def __init__(self, in_dim: int = SEQ_FEAT_DIM, channels: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            SGPMixerBlock(channels, dilation=1),
            SGPMixerBlock(channels, dilation=2),
            SGPMixerBlock(channels, dilation=4),
        )
        self.logit_head = nn.Conv1d(channels, 1, kernel_size=1)
        self.offset_head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, T, 72)
        h = self.blocks(self.stem(x.transpose(1, 2)))
        event_logits = self.logit_head(h).squeeze(1)
        offset_dt = 0.75 * torch.tanh(self.offset_head(h).squeeze(1))  # locks |dt| < 1 frame
        return {"event_logits": event_logits, "offset_dt": offset_dt}


def build_sequence_targets(
    n_frames: int,
    event_times: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-frame classification targets, dt offset targets, phase targets, and phase masks."""
    y_cls = np.zeros(n_frames, dtype=np.float32)
    y_dt = np.zeros(n_frames, dtype=np.float32)
    y_phase = np.zeros(n_frames, dtype=np.float32)
    phase_mask = np.zeros(n_frames, dtype=np.float32)
    for t_ev in event_times:
        f_idx = int(np.clip(round(float(t_ev)), 0, n_frames - 1))
        y_cls[f_idx] = 1.0
        y_dt[f_idx] = float(np.clip(float(t_ev) - float(f_idx), -0.75, 0.75))
        for d in range(-2, 3):
            fi = f_idx + d
            if 0 <= fi < n_frames:
                # Linear cosine-like slope from +0.8 before contact to -0.8 after contact (zero at exact contact)
                dt_true = float(fi) - float(t_ev)
                y_phase[fi] = float(np.clip(-0.4 * dt_true, -1.0, 1.0))
                phase_mask[fi] = 1.0
    return y_cls, y_dt, y_phase, phase_mask


def compute_sequence_loss(
    logits: torch.Tensor,
    y_cls: torch.Tensor,
    valid_seq_mask: torch.Tensor,
    pos_weight: float = 5.0,
    cos_phase: torch.Tensor | None = None,
    y_phase: torch.Tensor | None = None,
    phase_mask: torch.Tensor | None = None,
    offset_dt: torch.Tensor | None = None,
    y_dt: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute pos_weight=5.0 BCE loss + optional cosine zero-crossing MSE + offset regression loss."""
    pw = torch.tensor([float(pos_weight)], dtype=logits.dtype, device=logits.device)
    bce_raw = F.binary_cross_entropy_with_logits(logits, y_cls, pos_weight=pw, reduction="none")
    loss = (bce_raw * valid_seq_mask).sum() / (valid_seq_mask.sum() + 1e-6)

    if cos_phase is not None and y_phase is not None and phase_mask is not None:
        m = phase_mask * valid_seq_mask
        if float(m.sum()) > 0.5:
            loss = loss + 0.35 * (((cos_phase - y_phase) ** 2) * m).sum() / (m.sum() + 1e-6)

    if offset_dt is not None and y_dt is not None:
        pm = (y_cls > 0.5).float() * valid_seq_mask
        if float(pm.sum()) > 0.5:
            l1 = F.smooth_l1_loss(offset_dt, y_dt, reduction="none")
            loss = loss + 0.5 * (l1 * pm).sum() / (pm.sum() + 1e-6)
    return loss


def extract_zero_crossing_peaks(
    event_probs: np.ndarray,
    cos_phase: np.ndarray,
    pts_xy: np.ndarray | None = None,
    thresh: float = 0.45,
    min_sep: int = 3,
) -> list[tuple[float, float, float, float]]:
    """Decode EventNet `(prob, t*, x*, y*)` using `+` to `-` zero-crossings of cos_phase."""
    t_len = len(event_probs)
    peaks: list[int] = []
    for f in range(t_len):
        if event_probs[f] < thresh:
            continue
        left = event_probs[f - 1] if f > 0 else -1.0
        right = event_probs[f + 1] if f + 1 < t_len else -1.0
        if event_probs[f] >= left and event_probs[f] >= right:
            if not peaks or (f - peaks[-1]) >= min_sep:
                peaks.append(f)
            elif event_probs[f] > event_probs[peaks[-1]]:
                peaks[-1] = f

    out: list[tuple[float, float, float, float]] = []
    for f in peaks:
        t_star = float(f)
        # Search [f-1, f+1] for downward zero-crossing of cos_phase
        for f0 in (max(0, f - 1), f):
            if f0 + 1 < t_len and cos_phase[f0] > 0.0 >= cos_phase[f0 + 1]:
                denom = float(cos_phase[f0] - cos_phase[f0 + 1]) + 1e-6
                frac = float(np.clip(cos_phase[f0] / denom, 0.0, 1.0))
                t_star = float(f0) + frac
                break
        if pts_xy is not None and len(pts_xy) > 0:
            x = float(np.interp(t_star, np.arange(len(pts_xy)), pts_xy[:, 0]))
            y = float(np.interp(t_star, np.arange(len(pts_xy)), pts_xy[:, 1]))
        else:
            x, y = 0.0, 0.0
        out.append((float(event_probs[f]), t_star, x, y))
    return out


def decode_tdeed_events(
    event_probs: np.ndarray,
    offset_dt: np.ndarray,
    pts_xy: np.ndarray | None = None,
    thresh: float = 0.45,
    min_sep: int = 3,
) -> list[tuple[float, float, float, float]]:
    """Decode T-DEED/SGP-Mixer `(prob, t*, x*, y*)` locking sub-frame offset within |dt| < 1."""
    t_len = len(event_probs)
    peaks: list[int] = []
    for f in range(t_len):
        if event_probs[f] < thresh:
            continue
        left = event_probs[f - 1] if f > 0 else -1.0
        right = event_probs[f + 1] if f + 1 < t_len else -1.0
        if event_probs[f] >= left and event_probs[f] >= right:
            if not peaks or (f - peaks[-1]) >= min_sep:
                peaks.append(f)
            elif event_probs[f] > event_probs[peaks[-1]]:
                peaks[-1] = f

    out: list[tuple[float, float, float, float]] = []
    for f in peaks:
        dt = float(np.clip(offset_dt[f], -0.95, 0.95))
        t_star = float(np.clip(float(f) + dt, 0.0, max(0, t_len - 1)))
        if pts_xy is not None and len(pts_xy) > 0:
            x = float(np.interp(t_star, np.arange(len(pts_xy)), pts_xy[:, 0]))
            y = float(np.interp(t_star, np.arange(len(pts_xy)), pts_xy[:, 1]))
        else:
            x, y = 0.0, 0.0
        out.append((float(event_probs[f]), t_star, x, y))
    return out
