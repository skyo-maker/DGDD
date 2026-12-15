"""Detect hard cuts on a sampled grid of RGB uint8 pixels."""
import numpy as np


class ShotBoundaryDetector:
    def __init__(self):
        self.previous = None

    def update(self, frame):
        h, w = frame.shape[:2]
        rgb = frame[::max(1, h//27), ::max(1, w//48)][:27, :48].astype(np.float32) / 255.
        luma = .299*rgb[..., 0] + .587*rgb[..., 1] + .114*rgb[..., 2]
        hist = np.histogram(luma, bins=32, range=(0., 1.))[0] / luma.size
        previous = self.previous
        self.previous = luma, hist
        if previous is None or previous[0].shape != luma.shape:
            return False
        return np.abs(hist-previous[1]).sum() >= .42 and np.abs(luma-previous[0]).mean() >= .22
