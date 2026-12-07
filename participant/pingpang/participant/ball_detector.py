"""Three-frame visual localization with DARK/CoH subpixel peak decoding.

Implements NA04 & NA05:
- NA04: Replaces black-frame initialization with first-frame replication [f0, f0, f0]
  and supports first-window 3-channel backward backfill for f=0, 1.
- NA05: Unbiased subpixel peak decoding (DARK 2nd-order Taylor refinement with
  5x5 CoH probability-weighted centroid fallback) + low-threshold (0.20) Top-5
  candidate extraction with area, mass, major/minor axes, and orientation angle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IN_H, IN_W = 288, 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCORE_TH = 0.55
LOW_SCORE_TH = 0.20
OUT_CHANNEL = 1  # 3-channel heatmap corresponds to [old, mid, new]; mid is ch1


@dataclass(frozen=True)
class BallPeak:
    """Rich subpixel peak candidate in normalized 1920x1080 coordinates."""

    x: float
    y: float
    conf: float
    mass: float
    area: int
    major_axis: float
    minor_axis: float
    angle_rad: float

    def as_legacy_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.conf, self.mass)


def _subpixel_dark_coh(heat: np.ndarray, px: int, py: int) -> tuple[float, float]:
    """Subpixel refinement via DARK (2nd-order Taylor) with 5x5 CoH fallback."""
    h, w = heat.shape
    if 1 <= px < w - 1 and 1 <= py < h - 1:
        patch3 = np.log(np.clip(heat[py - 1 : py + 2, px - 1 : px + 2], 1e-6, 1.0))
        dx = 0.5 * (patch3[1, 2] - patch3[1, 0])
        dy = 0.5 * (patch3[2, 1] - patch3[0, 1])
        dxx = patch3[1, 2] - 2.0 * patch3[1, 1] + patch3[1, 0]
        dyy = patch3[2, 1] - 2.0 * patch3[1, 1] + patch3[0, 1]
        dxy = 0.25 * (patch3[2, 2] - patch3[2, 0] - patch3[0, 2] + patch3[0, 0])
        det = dxx * dyy - dxy * dxy
        # Only accept DARK step when Hessian is strictly negative-definite.
        if dxx < -1e-6 and det > 1e-8:
            off_x = -(dyy * dx - dxy * dy) / det
            off_y = -(-dxy * dx + dxx * dy) / det
            if abs(off_x) < 0.5 and abs(off_y) < 0.5:
                return float(px + off_x), float(py + off_y)

    # Fallback: 5x5 probability-weighted Center of Heatmap (CoH)
    x0, x1 = max(0, px - 2), min(w, px + 3)
    y0, y1 = max(0, py - 2), min(h, py + 3)
    sub = heat[y0:y1, x0:x1].astype(np.float64)
    total = float(sub.sum())
    if total <= 1e-12:
        return float(px), float(py)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    cx = float((xs * sub).sum() / total)
    cy = float((ys * sub).sum() / total)
    return cx, cy


def decode_heatmap_peaks(
    heat: np.ndarray,
    orig_w: int = 1920,
    orig_h: int = 1080,
    score_th: float = LOW_SCORE_TH,
    top_k: int = 5,
) -> list[BallPeak]:
    """Extract up to `top_k` subpixel peaks from a single (H, W) heatmap."""
    h, w = heat.shape
    mask = (heat > score_th).astype(np.uint8)
    if not mask.any():
        return []

    # 3x3 local maxima via dilation so nearby split blobs can still yield distinct peaks
    dilated = cv2.dilate(heat, np.ones((3, 3), np.float32))
    is_peak = (heat >= dilated - 1e-7) & (heat > score_th)
    py_list, px_list = np.nonzero(is_peak)
    if len(px_list) == 0:
        return []

    # Sort local peaks by confidence descending, suppress within 4px heatmap radius
    scores = heat[py_list, px_list]
    order = np.argsort(scores)[::-1]
    peaks: list[BallPeak] = []
    min_dist_sq = 16.0  # 4 px in 512x288 heatmap (~15 px in 1080p)

    for idx in order:
        px = int(px_list[idx])
        py = int(py_list[idx])
        if any((px - p_raw[0]) ** 2 + (py - p_raw[1]) ** 2 < min_dist_sq for p_raw in [
            (pk.x * w / orig_w, pk.y * h / orig_h) for pk in peaks
        ]):
            continue

        sx, sy = _subpixel_dark_coh(heat, px, py)

        # 5x5 local moment features (area, mass, major/minor axis, angle)
        x0, x1 = max(0, px - 2), min(w, px + 3)
        y0, y1 = max(0, py - 2), min(h, py + 3)
        sub = heat[y0:y1, x0:x1].astype(np.float64)
        sub_mask = sub > score_th
        area = int(np.count_nonzero(sub_mask))
        weights = np.where(sub_mask, sub, 0.0)
        mass = float(weights.sum())

        major_axis = 1.0
        minor_axis = 1.0
        angle_rad = 0.0
        if mass > 1e-12 and area >= 2:
            ys, xs = np.mgrid[y0:y1, x0:x1]
            mx = float((xs * weights).sum() / mass)
            my = float((ys * weights).sum() / mass)
            cxx = float(((xs - mx) ** 2 * weights).sum() / mass)
            cyy = float(((ys - my) ** 2 * weights).sum() / mass)
            cxy = float(((xs - mx) * (ys - my) * weights).sum() / mass)
            cov = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 0.0)
            minor_axis = float(2.0 * np.sqrt(eigvals[0]))
            major_axis = float(2.0 * np.sqrt(eigvals[1]))
            angle_rad = float(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))

        peaks.append(
            BallPeak(
                x=float(sx * orig_w / w),
                y=float(sy * orig_h / h),
                conf=float(heat[py, px]),
                mass=mass,
                area=area,
                major_axis=major_axis,
                minor_axis=minor_axis,
                angle_rad=angle_rad,
            )
        )
        if len(peaks) >= top_k:
            break

    return peaks


class BallDetector:
    """球检测器：依赖一个外部传入的推理函数 _infer（输入 (1,9,H,W)，输出热图）。"""

    def __init__(self, infer_fn, onnx_path: str | Path):
        self._infer = infer_fn
        self.onnx_path = Path(onnx_path)
        self.reset()

    # ── 预处理 ──────────────────────────────────────────────────────────────
    @staticmethod
    def _normalize(frame_rgb: np.ndarray) -> np.ndarray:
        """(H,W,3) uint8 -> (3,288,512) float32 归一化。"""
        x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def reset(self) -> None:
        # NA04: Do not pre-fill black frames; replicate first real frame on arrival.
        self._buf: list[np.ndarray] = []

    # ── 推理 + 解码 ─────────────────────────────────────────────────────────
    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        """返回 {"x","y","conf"}（原分辨率像素）或 None。当前帧结果对应 ch1（滞后 1 帧）。"""
        return self.infer_input(self.build_input(frame_rgb), orig_w, orig_h)

    def build_input(self, frame_rgb: np.ndarray) -> np.ndarray:
        """CPU preprocessing can run ahead of the single GPU inference worker."""
        norm = self._normalize(frame_rgb)
        if not self._buf:
            # NA04: Initialize buffer with [f0, f0, f0] instead of black frames.
            self._buf = [norm, norm, norm]
        else:
            self._buf.append(norm)
            self._buf = self._buf[-3:]
        return np.concatenate(self._buf, axis=0)[None]

    def flush_last(self, orig_w: int, orig_h: int) -> dict | None:
        """Repeat the final frame so the middle output refers to the real last frame."""
        return self.infer_input(self.build_flush_input(), orig_w, orig_h)

    def build_flush_input(self) -> np.ndarray:
        if not self._buf:
            blank = self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
            self._buf = [blank, blank, blank]
        self._buf.append(self._buf[-1])
        self._buf = self._buf[-3:]
        return np.concatenate(self._buf, axis=0)[None]

    def infer_input(self, inp: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        """Decode center channel using DARK/CoH subpixel peak decoding."""
        heat = self._infer(inp)[0, OUT_CHANNEL]
        peaks = decode_heatmap_peaks(
            heat, orig_w=orig_w, orig_h=orig_h, score_th=SCORE_TH, top_k=1
        )
        if not peaks:
            return None
        top = peaks[0]
        return {"x": top.x, "y": top.y, "conf": top.conf}

    def infer_candidates(self, inp: np.ndarray, score_th: float = 0.35, top_k: int = 5) -> list:
        """Return up to `top_k` candidates/channel in a 1920 x 1080 plane.

        For an input ending at f, channels 0/1/2 represent f-2/f-1/f.
        """
        result = []
        for heat in self._infer(inp)[0]:
            peaks = decode_heatmap_peaks(
                heat, orig_w=1920, orig_h=1080, score_th=score_th, top_k=top_k
            )
            result.append([p.as_legacy_tuple() for p in peaks])
        return result

    def infer_top5_peaks(
        self, inp: np.ndarray, score_th: float = LOW_SCORE_TH, top_k: int = 5
    ) -> list[list[BallPeak]]:
        """NA05: Return rich Top-5 BallPeak candidates per channel at low threshold (0.20)."""
        return [
            decode_heatmap_peaks(
                heat, orig_w=1920, orig_h=1080, score_th=score_th, top_k=top_k
            )
            for heat in self._infer(inp)[0]
        ]

    def infer_with_optional_flip_tta(
        self,
        inp: np.ndarray,
        score_th: float = LOW_SCORE_TH,
        top_k: int = 5,
        tta_low: float = 0.15,
        tta_high: float = 0.45,
        force_tta: bool = False,
    ) -> tuple[list[list[BallPeak]], bool]:
        """NA36: On-demand horizontal-flip TTA only for low-confidence or gap frames."""
        heats = self._infer(inp)[0]  # (3, H, W)
        mid_max = float(heats[OUT_CHANNEL].max())
        trigger = force_tta or (tta_low <= mid_max <= tta_high)
        if trigger:
            inp_flip = np.ascontiguousarray(inp[:, :, :, ::-1])
            heats_flip = self._infer(inp_flip)[0][:, :, ::-1]
            heats = 0.5 * (heats + heats_flip)
        peaks_per_ch = [
            decode_heatmap_peaks(
                heat, orig_w=1920, orig_h=1080, score_th=score_th, top_k=top_k
            )
            for heat in heats
        ]
        return peaks_per_ch, trigger
