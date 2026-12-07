"""Table geometry: 13-keypoint calibration, PnLCalib line refinement, metric homography, and dynamic tracking.

Covers NA12, NA14, NA15, NA17, NA18 while preserving backward compatibility with
the existing TableDetector, local_box, and refine_polygon APIs.
"""

from __future__ import annotations

import cv2
import numpy as np

# Standard ITTF table dimensions (meters): 2.74m x 1.525m
TABLE_HALF_LEN_M = 1.37
TABLE_HALF_WID_M = 0.7625

# Canonical 13-keypoint metric coordinates (u, v) in meters:
# 0..3: TL, TR, BR, BL corners
# 4..7: T_mid, R_mid, B_mid, L_mid edge midpoints
# 8: center
# 9..10: net bottom left/right; 11..12: net top left/right (projected on table plane at u=0)
CANONICAL_13_METRIC = np.array(
    [
        [-TABLE_HALF_LEN_M, -TABLE_HALF_WID_M],
        [TABLE_HALF_LEN_M, -TABLE_HALF_WID_M],
        [TABLE_HALF_LEN_M, TABLE_HALF_WID_M],
        [-TABLE_HALF_LEN_M, TABLE_HALF_WID_M],
        [0.0, -TABLE_HALF_WID_M],
        [TABLE_HALF_LEN_M, 0.0],
        [0.0, TABLE_HALF_WID_M],
        [-TABLE_HALF_LEN_M, 0.0],
        [0.0, 0.0],
        [0.0, -TABLE_HALF_WID_M],
        [0.0, TABLE_HALF_WID_M],
        [0.0, -TABLE_HALF_WID_M],
        [0.0, TABLE_HALF_WID_M],
    ],
    dtype=np.float32,
)


class TableDetector:
    def __init__(self, infer_fn):
        self.infer = infer_fn

    @staticmethod
    def prepare(frame_rgb):
        small = cv2.resize(frame_rgb, (320, 192))
        return np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32) / 255

    @staticmethod
    def prepare_with_edges(frame_rgb: np.ndarray, size: tuple[int, int] = (320, 192)) -> np.ndarray:
        """NA12: Prepare 4-channel input [R, G, B, SobelEdge] normalized to [0, 1]."""
        small = cv2.resize(frame_rgb, size, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.clip(np.hypot(gx, gy) / 255.0, 0.0, 1.0)[..., None]
        rgb = small.astype(np.float32) / 255.0
        stacked = np.concatenate([rgb, edge], axis=2)
        return np.ascontiguousarray(stacked.transpose(2, 0, 1)[None], dtype=np.float32)

    def detect(self, inp):
        logits = self.infer(inp)[0, 0]
        n, _, stats, _ = cv2.connectedComponentsWithStats((logits > 0).astype(np.uint8), 8)
        if n < 2:
            return None
        x, y, w, h, area = stats[1 + np.argmax(stats[1:, 4])]
        if area < 12 or w < 4 or h < 2:
            return None
        return np.array(
            [x / 80 * 1920, y / 48 * 1080, (x + w) / 80 * 1920, (y + h) / 48 * 1080]
        )


def local_box(observations, frame_id):
    valid = [(f, b) for f, b in observations if b is not None]
    if not valid:
        return None
    nearest = sorted(valid, key=lambda item: abs(item[0] - frame_id))[:3]
    return np.median([b for _, b in nearest], axis=0)


def _fit_line_ransac(pts: np.ndarray, iters: int = 80, thresh: float = 2.0) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit 2D line (point, unit_dir) via RANSAC on (N, 2) points."""
    if len(pts) < 4:
        return None
    rng = np.random.default_rng(7)
    best_inliers = None
    best_count = 0
    n = len(pts)
    for _ in range(iters):
        i, j = rng.choice(n, size=2, replace=False)
        d = pts[j] - pts[i]
        norm = float(np.linalg.norm(d))
        if norm < 1e-3:
            continue
        u = d / norm
        # Perpendicular distance
        diff = pts - pts[i]
        dist = np.abs(diff[:, 0] * u[1] - diff[:, 1] * u[0])
        inliers = dist < thresh
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
    if best_inliers is None or best_count < 3:
        return None
    in_pts = pts[best_inliers]
    mean_pt = in_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(in_pts - mean_pt)
    direction = vh[0]
    return mean_pt, direction


def _intersect_lines(l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    p1, d1 = l1
    p2, d2 = l2
    det = float(d1[0] * (-d2[1]) - d1[1] * (-d2[0]))
    if abs(det) < 1e-6:
        return None
    rhs = p2 - p1
    t = float((rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det)
    return p1 + t * d1


def refine_corners_pnlcalib(
    image_rgb: np.ndarray,
    init_corners_4x2: np.ndarray,
    strip_half_width: int = 12,
) -> np.ndarray:
    """NA14: Refine 4 table corners via RANSAC white-line intersection along table edges."""
    corners = np.asarray(init_corners_4x2, dtype=np.float32).copy()
    if corners.shape != (4, 2):
        return corners
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0)
    score_map = np.maximum(gray - bg, 0.0)

    lines: list[tuple[np.ndarray, np.ndarray] | None] = []
    for e_idx in range(4):
        p0 = corners[e_idx]
        p1 = corners[(e_idx + 1) % 4]
        edge_vec = p1 - p0
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len < 10.0:
            lines.append(None)
            continue
        u = edge_vec / edge_len
        n = np.array([-u[1], u[0]], dtype=np.float32)

        # Sample subpixel line centers along [0.15, 0.85] of edge
        cand_pts = []
        offs = np.arange(-strip_half_width, strip_half_width + 1, dtype=np.float32)
        for s in np.linspace(0.15 * edge_len, 0.85 * edge_len, 28):
            base = p0 + s * u
            qs = base[None, :] + offs[:, None] * n[None, :]
            qx = np.rint(qs[:, 0]).astype(int)
            qy = np.rint(qs[:, 1]).astype(int)
            valid = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
            if not valid.any():
                continue
            vals = np.zeros(len(offs), dtype=np.float32)
            vals[valid] = score_map[qy[valid], qx[valid]]
            peak_val = float(vals.max())
            if peak_val <= 5.0:
                continue
            peak_idx = int(np.argmax(vals))
            w_mask = (np.abs(np.arange(len(offs)) - peak_idx) <= 2) & (vals > 0.3 * peak_val)
            weights = vals[w_mask]
            sub_off = float(np.sum(offs[w_mask] * weights) / max(1e-6, float(np.sum(weights))))
            cand_pts.append(base + sub_off * n)

        line = _fit_line_ransac(np.asarray(cand_pts, dtype=np.float32), thresh=1.2) if len(cand_pts) >= 6 else None
        lines.append(line)

    refined = corners.copy()
    for i in range(4):
        l_prev = lines[(i - 1) % 4]
        l_curr = lines[i]
        if l_prev is not None and l_curr is not None:
            inter = _intersect_lines(l_prev, l_curr)
            if inter is not None and np.linalg.norm(inter - corners[i]) < 25.0:
                refined[i] = inter.astype(np.float32)
    return refined


class TableHomography:
    """NA15: Canonical metric table coordinates (u,v) in [-1.37,1.37] x [-0.7625,0.7625] m."""

    def __init__(self, img_corners_4x2: np.ndarray):
        src = CANONICAL_13_METRIC[:4]
        dst = np.asarray(img_corners_4x2, dtype=np.float32)
        self.H_m2i, _ = cv2.findHomography(src, dst, method=0)
        if self.H_m2i is None:
            raise ValueError("Degenerate corners for homography")
        self.H_i2m = np.linalg.inv(self.H_m2i)

    def img_to_metric(self, x: float, y: float) -> tuple[float, float]:
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.H_i2m)[0, 0]
        return float(out[0]), float(out[1])

    def metric_to_img(self, u: float, v: float) -> tuple[float, float]:
        pt = np.array([[[u, v]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.H_m2i)[0, 0]
        return float(out[0]), float(out[1])

    def is_inside_table(self, x: float, y: float, margin_m: float = 0.03) -> bool:
        u, v = self.img_to_metric(x, y)
        return abs(u) <= TABLE_HALF_LEN_M + margin_m and abs(v) <= TABLE_HALF_WID_M + margin_m

    def signed_edge_distance(self, x: float, y: float) -> float:
        """Positive inside table, negative outside (in meters)."""
        u, v = self.img_to_metric(x, y)
        du = TABLE_HALF_LEN_M - abs(u)
        dv = TABLE_HALF_WID_M - abs(v)
        return float(min(du, dv))


class DynamicTableTracker:
    """NA17: Dynamic camera table tracker with Huber-like smoothing & shot-cut reset."""

    def __init__(self, alpha: float = 0.35, cut_thresh_px: float = 80.0):
        self.alpha = float(alpha)
        self.cut_thresh_px = float(cut_thresh_px)
        self._smooth_box: np.ndarray | None = None
        self.history: list[tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self._smooth_box = None
        self.history.clear()

    def update(self, frame_id: int, box: np.ndarray | None) -> np.ndarray | None:
        if box is None:
            return self._smooth_box
        b = np.asarray(box, dtype=np.float32)
        if self._smooth_box is None:
            self._smooth_box = b.copy()
        else:
            diff = float(np.max(np.abs(b - self._smooth_box)))
            if diff > self.cut_thresh_px:
                # Shot cut detected: reset immediately
                self._smooth_box = b.copy()
            else:
                self._smooth_box = (1.0 - self.alpha) * self._smooth_box + self.alpha * b
        self.history.append((frame_id, self._smooth_box.copy()))
        return self._smooth_box


def select_main_table(
    candidate_boxes: list[np.ndarray],
    ball_points_1080: list[tuple[float, float]] | None = None,
) -> np.ndarray | None:
    """NA18: Lock onto the primary match table in multi-table halls."""
    if not candidate_boxes:
        return None
    if len(candidate_boxes) == 1:
        return candidate_boxes[0]

    best_score = -1.0
    best_box = candidate_boxes[0]
    for box in candidate_boxes:
        x1, y1, x2, y2 = box
        area = max(1.0, float((x2 - x1) * (y2 - y1)))
        # Foreground prominence (lower-center preference)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        center_bonus = 1.0 - 0.3 * (abs(cx - 960.0) / 960.0)
        ball_hits = 0
        if ball_points_1080:
            for bx, by in ball_points_1080:
                if x1 - 40 <= bx <= x2 + 40 and y1 - 80 <= by <= y2 + 40:
                    ball_hits += 1
        score = area * center_bonus * (1.0 + 0.1 * ball_hits)
        if score > best_score:
            best_score = score
            best_box = box
    return best_box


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
        lab.reshape(-1, 3),
        5,
        None,
        (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, 0.5),
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    h, w = crop.shape[:2]
    labels = labels.reshape(h, w)
    options = []
    for c in range(5):
        dist = np.linalg.norm(centers[:, 1:] - centers[c, 1:], axis=1)
        compatible = (dist < 25) & (np.abs(centers[:, 0] - centers[c, 0]) < 85)
        mask = np.isin(labels, np.flatnonzero(compatible)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        useful = [p for p in contours if cv2.contourArea(p) > 0.035 * w * h]
        if not useful:
            continue
        hull = cv2.convexHull(np.concatenate(useful))
        hull_area = cv2.contourArea(hull)
        if not 0.15 * w * h < hull_area < 0.94 * w * h:
            continue
        area = sum(cv2.contourArea(p) for p in useful)
        center_inside = cv2.pointPolygonTest(hull, (w / 2, h / 2), False) >= 0
        options.append((area * (1 if center_inside else 0.35), hull))
    if not options:
        return None
    hull = max(options, key=lambda item: item[0])[1].reshape(-1, 2)
    # Different lighting on the two halves can otherwise yield half a table.
    if np.ptp(hull[:, 0]) < 0.72 * w or np.ptp(hull[:, 1]) < 0.65 * h:
        return None
    return ((hull + [x1, y1]) * 4).astype(np.float32)


class AdaptiveTableScheduler:
    """NA40: Sparse keyframe scheduler (every 10f static, densify to every 2f on camera motion)."""

    def __init__(
        self,
        static_interval: int = 10,
        dynamic_interval: int = 2,
        motion_thresh_px: float = 6.0,
        cooldown_checks: int = 4,
    ):
        self.static_interval = int(static_interval)
        self.dynamic_interval = int(dynamic_interval)
        self.motion_thresh_px = float(motion_thresh_px)
        self.cooldown_checks = int(cooldown_checks)
        self._last_box: np.ndarray | None = None
        self._dynamic_ttl = 0

    def reset(self) -> None:
        self._last_box = None
        self._dynamic_ttl = 0

    @property
    def current_interval(self) -> int:
        return self.dynamic_interval if self._dynamic_ttl > 0 else self.static_interval

    def should_run(self, frame_id: int) -> bool:
        return frame_id == 0 or (frame_id % self.current_interval == 0)

    def observe(self, box: np.ndarray | None) -> int:
        if box is not None:
            b = np.asarray(box, dtype=np.float32)
            if self._last_box is not None:
                delta = float(np.max(np.abs(b - self._last_box)))
                if delta > self.motion_thresh_px:
                    self._dynamic_ttl = self.cooldown_checks
                elif self._dynamic_ttl > 0:
                    self._dynamic_ttl -= 1
            self._last_box = b.copy()
        return self.current_interval


class OnlineTableDomainAdapter:
    """NA37: Unsupervised in-video TTA calibrating LAB table color prior from median background."""

    def __init__(self, max_init_frames: int = 30):
        self.max_init_frames = int(max_init_frames)
        self.lab_mean: np.ndarray | None = None
        self.lab_std: np.ndarray | None = None

    def fit(self, frames_rgb: list[np.ndarray], table_box_1080: np.ndarray) -> dict[str, list[float]] | None:
        if not frames_rgb or table_box_1080 is None:
            return None
        sample = frames_rgb[: self.max_init_frames]
        med = np.median(sample, axis=0).astype(np.uint8)
        h, w = med.shape[:2]
        sx, sy = w / 1920.0, h / 1080.0
        x1, y1, x2, y2 = table_box_1080
        # Use central 60% of box to avoid border/background contamination
        cx1 = max(0, int((x1 + 0.2 * (x2 - x1)) * sx))
        cx2 = min(w, int((x2 - 0.2 * (x2 - x1)) * sx))
        cy1 = max(0, int((y1 + 0.2 * (y2 - y1)) * sy))
        cy2 = min(h, int((y2 - 0.2 * (y2 - y1)) * sy))
        crop = med[cy1:cy2, cx1:cx2]
        if crop.size < 30:
            return None
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
        self.lab_mean = lab.mean(axis=0)
        self.lab_std = np.maximum(lab.std(axis=0), 5.0)
        return {"lab_mean": self.lab_mean.tolist(), "lab_std": self.lab_std.tolist()}

    def score_table_mask(self, frame_rgb: np.ndarray, sigma_thresh: float = 2.8) -> np.ndarray:
        """Return soft probability mask [0, 1] of pixels matching calibrated table color."""
        if self.lab_mean is None or self.lab_std is None:
            return np.zeros(frame_rgb.shape[:2], dtype=np.float32)
        lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        z = np.linalg.norm((lab - self.lab_mean) / self.lab_std, axis=2)
        return np.clip(1.0 - z / max(1e-3, sigma_thresh * 1.5), 0.0, 1.0).astype(np.float32)
