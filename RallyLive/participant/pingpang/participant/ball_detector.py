"""Three-frame visual localization with connected heatmap components.

The network is shared with the reference; temporal voting and event inference
are independent. All three output channels are retained, with explicit frame
alignment. No additional model evaluation is needed for three-window voting.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IN_H, IN_W = 288, 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCORE_TH = 0.55
OUT_CHANNEL = 1  # 3 通道热图对应 buffer 的 [旧, 中, 新] 三帧，取中间帧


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
        self._buf = []

    # ── 推理 + 解码 ─────────────────────────────────────────────────────────
    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        """返回 {"x","y","conf"}（原分辨率像素）或 None。当前帧结果对应 ch1（滞后 1 帧）。"""
        return self.infer_input(self.build_input(frame_rgb), orig_w, orig_h)

    def build_input(self, frame_rgb: np.ndarray) -> np.ndarray:
        """CPU preprocessing can run ahead of the single GPU inference worker."""
        frame = self._normalize(frame_rgb)
        if not self._buf:
            self._buf = [frame, frame]  # New A: pad with the first real image of this shot.
        self._buf.append(frame)
        self._buf = self._buf[-3:]
        return np.concatenate(self._buf, axis=0)[None]

    def flush_last(self, orig_w: int, orig_h: int) -> dict | None:
        """Repeat the final frame so the middle output refers to the real last frame."""
        return self.infer_input(self.build_flush_input(), orig_w, orig_h)

    def build_flush_input(self) -> np.ndarray:
        self._buf.append(self._buf[-1])
        self._buf = self._buf[-3:]
        return np.concatenate(self._buf, axis=0)[None]

    def infer_input(self, inp: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        """Thread-safe with respect to the frame buffer; the model is one worker."""
        heat = self._infer(inp)[0, OUT_CHANNEL]        # (288,512) sigmoid 已含
        mask = (heat > SCORE_TH).astype(np.uint8)
        if not mask.any():
            return None
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None
        masses = np.bincount(labels.ravel(), weights=(heat * mask).ravel(),
                             minlength=n)
        masses[0] = 0
        component = int(np.argmax(masses))
        ys, xs = np.nonzero(labels == component)
        w = heat[ys, xs].astype(np.float64)
        total = w.sum()
        cx = float((xs * w).sum() / total)
        cy = float((ys * w).sum() / total)
        return {
            "x": cx * orig_w / IN_W,
            "y": cy * orig_h / IN_H,
            "conf": float(w.max()),
        }

    def infer_candidates(self, inp: np.ndarray) -> list:
        """Return up to three components/channel in a 1920 x 1080 plane.

        For an input ending at f, channels 0/1/2 represent f-2/f-1/f.
        Coordinates stay in this normalized plane until final output scaling.
        """
        result = []
        for heat in self._infer(inp)[0]:
            mask = (heat > .35).astype(np.uint8)
            n, labels, _, _ = cv2.connectedComponentsWithStats(mask, 8)
            masses = np.bincount(labels.ravel(), weights=(heat * mask).ravel(),
                                 minlength=n)
            masses[0] = 0
            found = []
            for component in np.argsort(masses)[::-1][:3]:
                if masses[component] <= 0:
                    continue
                yy, xx = np.nonzero(labels == component)
                weights = heat[yy, xx]
                found.append((float(np.dot(xx, weights) / weights.sum() * 1920 / IN_W),
                              float(np.dot(yy, weights) / weights.sum() * 1080 / IN_H),
                              float(weights.max()), float(weights.sum())))
            result.append(found)
        return result
