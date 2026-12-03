"""Table geometry learned from training bounding boxes, with image refinement."""
from __future__ import annotations

import cv2
import numpy as np


class TableDetector:
    def __init__(self, infer_fn):
        self.infer = infer_fn

    @staticmethod
    def prepare(frame_rgb):
        small = cv2.resize(frame_rgb, (320, 192))
        return np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32) / 255

    def detect(self, inp):
        logits = self.infer(inp)[0, 0]
        n, _, stats, _ = cv2.connectedComponentsWithStats((logits > 0).astype(np.uint8), 8)
        if n < 2:
            return None
        x, y, w, h, area = stats[1 + np.argmax(stats[1:, 4])]
        if area < 12 or w < 4 or h < 2:
            return None
        return np.array([x / 80 * 1920, y / 48 * 1080,
                         (x + w) / 80 * 1920, (y + h) / 48 * 1080])


def local_box(observations, frame_id):
    valid = [(f, b) for f, b in observations if b is not None]
    if not valid:
        return None
    nearest = sorted(valid, key=lambda item: abs(item[0] - frame_id))[:3]
    return np.median([b for _, b in nearest], axis=0)


def refine_polygon(images_rgb, box):
    """Refine only inside the learned ROI; reject small/partial color fragments."""
    if box is None or not images_rgb:
        return None
    median = np.median(images_rgb, axis=0).astype(np.uint8)
    x1, y1, x2, y2 = np.rint(np.asarray(box) / 4).astype(int)
    x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
    x2, y2 = min(480, x2 + 4), min(270, y2 + 4)
    crop = median[y1:y2, x1:x2]
    if crop.size < 30:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Local deterministic clustering; no image, video ID or scene lookup.
    cv2.setRNGSeed(7)
    _, labels, centers = cv2.kmeans(
        lab.reshape(-1, 3), 5, None,
        (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, .5),
        3, cv2.KMEANS_PP_CENTERS)
    h, w = crop.shape[:2]
    labels = labels.reshape(h, w)
    options = []
    for c in range(5):
        dist = np.linalg.norm(centers[:, 1:] - centers[c, 1:], axis=1)
        compatible = (dist < 25) & (np.abs(centers[:, 0] - centers[c, 0]) < 85)
        mask = np.isin(labels, np.flatnonzero(compatible)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        useful = [p for p in contours if cv2.contourArea(p) > .035 * w * h]
        if not useful:
            continue
        hull = cv2.convexHull(np.concatenate(useful))
        hull_area = cv2.contourArea(hull)
        if not .15 * w * h < hull_area < .94 * w * h:
            continue
        area = sum(cv2.contourArea(p) for p in useful)
        center_inside = cv2.pointPolygonTest(hull, (w / 2, h / 2), False) >= 0
        options.append((area * (1 if center_inside else .35), hull))
    if not options:
        return None
    hull = max(options, key=lambda item: item[0])[1].reshape(-1, 2)
    # Different lighting on the two halves can otherwise yield half a table.
    if np.ptp(hull[:, 0]) < .72 * w or np.ptp(hull[:, 1]) < .65 * h:
        return None
    return ((hull + [x1, y1]) * 4).astype(np.float32)
