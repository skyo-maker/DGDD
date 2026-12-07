"""NB09/NB19: Table shadow/reflection convergence channel (Ch6) and AdaSpot-style 1080p
5-frame spatiotemporal Patch event verifier (ConvNeXt-Nano + Temporal Shift + offset head)."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - pure NumPy fallback for local Python envs
    cv2 = None  # type: ignore

PATCH_EVENT_CLASSES = (
    "bounce",
    "racket_hit",
    "juggle",
    "serve_toss",
    "net_edge",
    "background_valid_false",
)


def _rasterize_polygon_patch(
    polygon: np.ndarray | None,
    x0: int,
    y0: int,
    patch_size: int,
    box_fallback: Sequence[float] | None = None,
) -> np.ndarray:
    """Rasterize 1080p table polygon (or fallback bbox) onto local (H, W) float32 mask."""
    mask = np.zeros((patch_size, patch_size), dtype=np.float32)
    if polygon is not None and len(polygon) >= 3:
        poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).copy()
        poly[:, 0] -= float(x0)
        poly[:, 1] -= float(y0)
        if cv2 is not None and hasattr(cv2, "fillPoly"):
            pts_i = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts_i], 1.0)
            return mask
        # Pure NumPy vectorized scanline polygon test
        yy, xx = np.mgrid[0:patch_size, 0:patch_size]
        inside = np.zeros((patch_size, patch_size), dtype=bool)
        n = len(poly)
        for i in range(n):
            x1, y1 = float(poly[i, 0]), float(poly[i, 1])
            x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
            cond = (y1 > yy) != (y2 > yy)
            x_int = (x2 - x1) * (yy - y1) / ((y2 - y1) + 1e-9) + x1
            inside ^= cond & (xx < x_int)
        mask[inside] = 1.0
        return mask

    if box_fallback is not None:
        bx1 = max(0, int(np.floor(float(box_fallback[0]) - x0)))
        by1 = max(0, int(np.floor(float(box_fallback[1]) - y0)))
        bx2 = min(patch_size, int(np.ceil(float(box_fallback[2]) - x0)))
        by2 = min(patch_size, int(np.ceil(float(box_fallback[3]) - y0)))
        if bx2 > bx1 and by2 > by1:
            mask[by1:by2, bx1:bx2] = 1.0
    else:
        mask[:, :] = 1.0
    return mask


def compute_table_shadow_channel(
    rgb_patch: np.ndarray,
    table_mask_patch: np.ndarray,
    ball_xy_in_patch: tuple[float, float] = (64.0, 64.0),
    radial_sigma: float = 28.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """NB09: Compute monocular Z=0 table shadow/reflection convergence map & scalar cues.

    Detects local dark deficit relative to surrounding table pixels below/near the ball.
    When the ball contacts the table, its dark shadow/reflection converges to the ball center
    so ``shadow_ball_dist_px -> 0`` and ``shadow_contact_score -> 1``.
    """
    h, w = rgb_patch.shape[:2]
    arr = rgb_patch.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    tmask = (table_mask_patch > 0.5).astype(np.float32)
    cov = float(tmask.mean())

    bx, by = float(ball_xy_in_patch[0]), float(ball_xy_in_patch[1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = (xx - bx) ** 2 + (yy - by) ** 2

    # Estimate clean table luminance from table pixels outside ball core (r > 7px)
    bg_region = (tmask > 0.5) & (dist2 > 49.0)
    if np.count_nonzero(bg_region) >= 32:
        bg_lum = float(np.percentile(gray[bg_region], 65.0))
    elif np.count_nonzero(tmask > 0.5) >= 8:
        bg_lum = float(np.median(gray[tmask > 0.5]))
    else:
        bg_lum = float(np.median(gray))

    # Dark deficit emphasizes cast shadow / contact occlusion on the table surface
    dark_deficit = np.clip((bg_lum - gray) / max(0.08, bg_lum), 0.0, 1.0) * tmask
    # Exclude direct bright ball highlights inside tiny core r < 3.5px? No: preserve immediate underside dark edge
    # Suppress distant unrelated shadows outside ball vicinity and mildly favor lower/near hemisphere
    lower_bias = np.where(yy >= by - 4.0, 1.0, 0.45).astype(np.float32)
    radial = np.exp(-dist2 / max(1.0, 2.0 * radial_sigma * radial_sigma)).astype(np.float32)
    shadow_map = np.clip(dark_deficit * radial * lower_bias * 2.5, 0.0, 1.0).astype(np.float32)

    # Locate shadow centroid / weighted peak near the ball (r <= 36 px)
    search_mask = (dist2 <= 36.0 * 36.0) & (dark_deficit > 0.12) & (tmask > 0.5) & (yy >= by - 3.0)
    if np.count_nonzero(search_mask) >= 3:
        weights = dark_deficit[search_mask] * radial[search_mask]
        wsum = float(weights.sum()) + 1e-6
        sx = float((xx[search_mask] * weights).sum() / wsum)
        sy = float((yy[search_mask] * weights).sum() / wsum)
        shadow_dist = float(hypot(sx - bx, sy - by))
        peak_strength = float(np.max(dark_deficit[search_mask]))
        # High when dark shadow is both strong and tightly converged (<= 8px) to ball center
        contact_score = float(np.clip(peak_strength * np.exp(-(shadow_dist ** 2) / (2.0 * 9.0 * 9.0)) * 2.0, 0.0, 1.0))
    else:
        shadow_dist = float(radial_sigma * 1.5)
        contact_score = 0.0

    feats = {
        "shadow_ball_dist_px": shadow_dist,
        "shadow_contact_score": contact_score,
        "table_mask_coverage": cov,
    }
    return shadow_map, feats


def _crop_patch(frame: np.ndarray, x0: int, y0: int, patch_size: int) -> np.ndarray:
    h, w = frame.shape[:2]
    crop = np.zeros((patch_size, patch_size, 3), dtype=np.float32)
    sx1, sy1 = max(0, x0), max(0, y0)
    sx2, sy2 = min(w, x0 + patch_size), min(h, y0 + patch_size)
    if sx2 > sx1 and sy2 > sy1:
        dx1, dy1 = sx1 - x0, sy1 - y0
        dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
        part = frame[sy1:sy2, sx1:sx2].astype(np.float32)
        if part.max() > 1.5:
            part = part / 255.0
        crop[dy1:dy2, dx1:dx2] = part
    return crop


def extract_contact_patch_stack(
    frames_5: Sequence[np.ndarray],
    center_xy: tuple[float, float],
    ball_track_5: Sequence[tuple[float, float] | None] | None = None,
    polygon: np.ndarray | None = None,
    table_box: Sequence[float] | None = None,
    frame_wh: tuple[int, int] = (1920, 1080),
    patch_size: int = 128,
    use_shadow_channel: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build `(5, 7, patch_size, patch_size)` input stack + shadow convergence summary.

    Channels per frame:
      0..2: RGB normalized [0, 1]
      3:    Table surface binary mask
      4:    Ball center Gaussian heatmap (sigma = 4 px)
      5:    Temporal luminance delta |gray_t - gray_{t-1}|
      6:    NB09 table shadow/reflection convergence channel (zeros if disabled)
    """
    if len(frames_5) != 5:
        raise ValueError(f"Expected 5 frames for contact patch stack, got {len(frames_5)}")

    # Scale canonical 1080p coordinates onto actual frame resolution
    fh, fw = frames_5[2].shape[:2]
    sx = float(fw) / max(1.0, float(frame_wh[0]))
    sy = float(fh) / max(1.0, float(frame_wh[1]))
    cx = float(center_xy[0]) * sx
    cy = float(center_xy[1]) * sy
    half = patch_size // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half

    scaled_poly = None
    if polygon is not None and len(polygon) >= 3:
        scaled_poly = np.asarray(polygon, dtype=np.float32).copy()
        scaled_poly[:, 0] *= sx
        scaled_poly[:, 1] *= sy
    scaled_box = None
    if table_box is not None:
        scaled_box = (
            float(table_box[0]) * sx,
            float(table_box[1]) * sy,
            float(table_box[2]) * sx,
            float(table_box[3]) * sy,
        )
    table_mask = _rasterize_polygon_patch(scaled_poly, x0, y0, patch_size, scaled_box)

    yy, xx = np.mgrid[0:patch_size, 0:patch_size].astype(np.float32)
    stack = np.zeros((5, 7, patch_size, patch_size), dtype=np.float32)
    prev_gray = None
    shadow_dists: list[float] = []
    shadow_scores: list[float] = []

    for i, fr in enumerate(frames_5):
        rgb = _crop_patch(fr, x0, y0, patch_size)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if ball_track_5 is not None and ball_track_5[i] is not None:
            bx = float(ball_track_5[i][0]) * sx - x0  # type: ignore[index]
            by = float(ball_track_5[i][1]) * sy - y0  # type: ignore[index]
        else:
            bx, by = cx - x0, cy - y0
        gauss = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * 4.0 * 4.0)).astype(np.float32)
        tdiff = np.abs(gray - prev_gray) if prev_gray is not None else np.zeros_like(gray)
        prev_gray = gray

        stack[i, 0:3] = np.transpose(rgb, (2, 0, 1))
        stack[i, 3] = table_mask
        stack[i, 4] = gauss
        stack[i, 5] = tdiff

        if use_shadow_channel:
            smap, sfeats = compute_table_shadow_channel(rgb, table_mask, (bx, by))
            stack[i, 6] = smap
            shadow_dists.append(sfeats["shadow_ball_dist_px"])
            shadow_scores.append(sfeats["shadow_contact_score"])
        else:
            shadow_dists.append(42.0)
            shadow_scores.append(0.0)

    outer_dist = 0.5 * (shadow_dists[0] + shadow_dists[4])
    center_dist = shadow_dists[2]
    summary = {
        "shadow_min_dist_t0": float(center_dist),
        "shadow_contact_score_t0": float(shadow_scores[2]),
        "shadow_convergence_ratio": float((outer_dist + 1.0) / (center_dist + 1.0)),
        "table_mask_coverage": float(table_mask.mean()),
    }
    return stack, summary


class TemporalShift(nn.Module):
    """Bidirectional Temporal Shift Module (1/8 forward, 1/8 backward along T=5)."""

    def __init__(self, n_segment: int = 5, fold_div: int = 8):
        super().__init__()
        self.n_segment = n_segment
        self.fold_div = fold_div

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B*T, C, H, W)
        nt, c, h, w = x.shape
        t = self.n_segment
        if t <= 1 or nt % t != 0:
            return x
        b = nt // t
        fold = max(1, c // self.fold_div)
        xt = x.view(b, t, c, h, w)
        out = torch.zeros_like(xt)
        out[:, :-1, :fold] = xt[:, 1:, :fold]
        out[:, 1:, fold:2 * fold] = xt[:, :-1, fold:2 * fold]
        out[:, :, 2 * fold:] = xt[:, :, 2 * fold:]
        return out.reshape(nt, c, h, w)


class DepthwiseBlock(nn.Module):
    """Lightweight ConvNeXt/TSM residual stage."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, n_segment: int = 5):
        super().__init__()
        self.tsm = TemporalShift(n_segment=n_segment) if stride == 1 and in_c == out_c else nn.Identity()
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw1 = nn.Conv2d(in_c, out_c * 2, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(out_c * 2, out_c, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_c == out_c
            else nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.skip(x)
        h = self.tsm(x)
        h = self.bn1(self.dw(h))
        h = self.act(self.pw1(h))
        h = self.bn2(self.pw2(h))
        return F.gelu(h + res)


class ContactPatchVerifier(nn.Module):
    """NB19: 5-frame 128x128 spatiotemporal patch verifier with physical fusion & offset head."""

    def __init__(
        self,
        in_channels: int = 7,
        phys_dim: int = 16,
        num_classes: int = 6,
        n_frames: int = 5,
        base_ch: int = 24,
        use_shadow_channel: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.phys_dim = phys_dim
        self.num_classes = num_classes
        self.n_frames = n_frames
        self.use_shadow_channel = use_shadow_channel

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
        )  # 64x64
        self.stage1 = nn.Sequential(
            DepthwiseBlock(base_ch, base_ch, stride=1, n_segment=n_frames),
            DepthwiseBlock(base_ch, base_ch * 2, stride=2, n_segment=n_frames),
        )  # 32x32
        self.stage2 = nn.Sequential(
            DepthwiseBlock(base_ch * 2, base_ch * 2, stride=1, n_segment=n_frames),
            DepthwiseBlock(base_ch * 2, base_ch * 3, stride=2, n_segment=n_frames),
        )  # 16x16
        self.stage3 = nn.Sequential(
            DepthwiseBlock(base_ch * 3, base_ch * 4, stride=2, n_segment=n_frames),
            DepthwiseBlock(base_ch * 4, base_ch * 4, stride=1, n_segment=n_frames),
        )  # 8x8

        vis_dim = base_ch * 4
        self.temp_attn = nn.Sequential(
            nn.Linear(vis_dim, max(16, vis_dim // 2)),
            nn.GELU(),
            nn.Linear(max(16, vis_dim // 2), 1),
        )
        self.phys_mlp = (
            nn.Sequential(
                nn.Linear(phys_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
            )
            if phys_dim > 0
            else None
        )
        fused_dim = vis_dim + (32 if self.phys_mlp is not None else 0)
        self.head_shared = nn.Sequential(
            nn.Linear(fused_dim, 96),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.class_head = nn.Linear(96, num_classes)
        self.bounce_head = nn.Linear(96, 1)
        self.offset_head = nn.Linear(96, 3)  # (dt, dx, dy) sub-frame/sub-pixel offset

    def forward(
        self,
        patches: torch.Tensor,
        phys_feats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # patches: (B, T, C, H, W)
        if patches.ndim != 5:
            raise ValueError(f"Expected (B, T, C, H, W) tensor, got shape {tuple(patches.shape)}")
        b, t, c, h, w = patches.shape
        x = patches
        if not self.use_shadow_channel and c >= 7:
            x = x.clone()
            x[:, :, 6] = 0.0
        x = x.reshape(b * t, c, h, w)
        f = self.stage3(self.stage2(self.stage1(self.stem(x))))
        f = f.mean(dim=(-2, -1)).view(b, t, -1)  # (B, T, vis_dim)
        weights = torch.softmax(self.temp_attn(f), dim=1)
        vis_emb = (f * weights).sum(dim=1)  # (B, vis_dim)

        if self.phys_mlp is not None:
            if phys_feats is None:
                phys_feats = torch.zeros((b, self.phys_dim), dtype=vis_emb.dtype, device=vis_emb.device)
            p_emb = self.phys_mlp(phys_feats)
            fused = torch.cat([vis_emb, p_emb], dim=-1)
        else:
            fused = vis_emb

        rep = self.head_shared(fused)
        return {
            "class_logits": self.class_head(rep),
            "bounce_logit": self.bounce_head(rep).squeeze(-1),
            "offset_pred": self.offset_head(rep),
        }


@dataclass(frozen=True)
class PatchPrediction:
    bounce_prob: float
    predicted_class: str
    class_probs: dict[str, float]
    dt: float
    dx: float
    dy: float
    shadow_score: float


class PatchEventVerifier:
    """Runtime inference wrapper for NB09+NB19 5-frame Patch contact verification."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | None = None,
        use_shadow_channel: bool = True,
        patch_size: int = 128,
    ):
        self.patch_size = int(patch_size)
        self.use_shadow_channel = bool(use_shadow_channel)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model: ContactPatchVerifier | None = None
        if weights_path is not None and Path(weights_path).is_file():
            self.load_weights(weights_path)

    @property
    def available(self) -> bool:
        return self.model is not None

    def load_weights(self, weights_path: str | Path) -> None:
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("model_cfg", {}) if isinstance(ckpt, dict) else {}
        model = ContactPatchVerifier(
            in_channels=int(cfg.get("in_channels", 7)),
            phys_dim=int(cfg.get("phys_dim", 16)),
            num_classes=int(cfg.get("num_classes", 6)),
            base_ch=int(cfg.get("base_ch", 24)),
            use_shadow_channel=self.use_shadow_channel,
        )
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()
        self.model = model

    @torch.inference_mode()
    def predict_batch(
        self,
        stacks: np.ndarray,
        phys_feats: np.ndarray | None = None,
        shadow_scores: Sequence[float] | None = None,
    ) -> list[PatchPrediction]:
        if len(stacks) == 0:
            return []
        if self.model is None:
            raise RuntimeError("PatchEventVerifier has no loaded weights.")
        x = torch.from_numpy(np.asarray(stacks, dtype=np.float32)).to(self.device)
        pf = (
            torch.from_numpy(np.asarray(phys_feats, dtype=np.float32)).to(self.device)
            if phys_feats is not None
            else None
        )
        out = self.model(x, pf)
        b_probs = torch.sigmoid(out["bounce_logit"]).detach().cpu().numpy()
        c_probs = torch.softmax(out["class_logits"], dim=-1).detach().cpu().numpy()
        offsets = out["offset_pred"].detach().cpu().numpy()

        preds: list[PatchPrediction] = []
        for i in range(len(stacks)):
            cls_idx = int(np.argmax(c_probs[i]))
            cls_dict = {name: float(c_probs[i, j]) for j, name in enumerate(PATCH_EVENT_CLASSES)}
            preds.append(PatchPrediction(
                bounce_prob=float(b_probs[i]),
                predicted_class=PATCH_EVENT_CLASSES[cls_idx],
                class_probs=cls_dict,
                dt=float(offsets[i, 0]),
                dx=float(offsets[i, 1]),
                dy=float(offsets[i, 2]),
                shadow_score=float(shadow_scores[i]) if shadow_scores is not None else 0.0,
            ))
        return preds
