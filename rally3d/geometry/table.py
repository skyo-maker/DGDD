"""Recover the playing-surface quadrilateral from an estimated table region."""

from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera, CalibrationError, HALF_LENGTH, HALF_WIDTH, WORLD_CORNERS, fit_camera


def _table_box(frames):
    # The distributed preliminary model estimates only a search region.
    from participant.pingpang.participant.table_detector import TableDetector

    weights = (
        Path(__file__).resolve().parents[2] / "participant/pingpang/participant/weights/table.onnx"
    )
    if not weights.is_file():
        raise CalibrationError("缺少球台定位权重，请提供四角或台面框。")
    net = cv2.dnn.readNetFromONNX(str(weights))

    def infer(tensor):
        net.setInput(tensor)
        return net.forward()

    detector = TableDetector(infer)
    # The network outputs an 80x48 region. One player's shirt or a blocked
    # corner can move it several cells. Vote in the registered reference view.
    boxes = []
    for i in np.unique(np.linspace(0, len(frames)-1, min(len(frames), 3)).round().astype(int)):
        box = detector.detect(detector.prepare(frames[i][..., ::-1]))
        if box is not None:
            boxes.append(box)
    if not boxes:
        raise CalibrationError("未检测到完整球台，请手工选择四角。")
    h, w = frames[0].shape[:2]
    return np.median(boxes, axis=0) * [w / 1920, h / 1080, w / 1920, h / 1080]


def _working_image(frames, box):
    h, w = frames[0].shape[:2]
    left, top, right, bottom = np.asarray(box, dtype=float)
    bw, bh = right - left, bottom - top
    if bw < 12 or bh < 6:
        raise CalibrationError("球台搜索区域过小。")
    x = max(0, int(left - 0.18 * bw))
    # In a grazing view the net tape can be higher than the entire table ROI.
    y = max(0, int(top - max(0.32 * bh, 0.095 * bw)))
    end_x = min(w, int(np.ceil(right + 0.18 * bw)))
    end_y = min(h, int(np.ceil(bottom + 0.27 * bh)))
    if end_x <= x or end_y <= y:
        raise CalibrationError("球台搜索区域超出视频范围。")
    scale = min(1.0, 780 / (end_x - x))
    size = (round((end_x - x) * scale), round((end_y - y) * scale))
    if min(size) < 10:
        raise CalibrationError("球台搜索区域超出视频范围。")
    crops = [cv2.resize(im[y:end_y, x:end_x], size, interpolation=cv2.INTER_AREA) for im in frames]
    median = np.median(crops, axis=0).astype(np.uint8)
    origin = np.array([x, y])
    return median, (np.asarray(box).reshape(2, 2) - origin) * scale, origin, scale


def _segments(gray, box):
    center = box.mean(axis=0)
    span = box[1] - box[0]
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return []
    lines = lines.reshape(-1, 2, 2)
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    retained = []
    for idx in np.argsort(-lengths):
        if lengths[idx] < max(10.0, 0.11 * min(span)):
            break
        a, b = lines[idx]
        midpoint = (a + b) * 0.5
        if np.any(np.abs(midpoint - center) > span * [0.66, 0.75]):
            continue
        dx, dy = (b - a) / lengths[idx]
        normal = np.array([dy, -dx])
        if normal @ (midpoint - center) < 0:
            normal = -normal
        distance = normal @ (midpoint - center)
        if distance < 0.16 * (abs(normal) @ span):
            continue
        line = np.r_[normal, -normal @ midpoint]
        # Keep both borders of a painted line if they are visibly separated.
        if any(
            normal @ prev[:2] > 0.9994 and abs(prev[:2] @ midpoint + prev[2]) < 2.0
            for prev in retained
        ):
            continue
        retained.append(line)
        if len(retained) >= 48:
            break
    return np.asarray(retained)


def _take(image, points):
    indices = np.rint(points).astype(int)
    return image[
        indices[..., 1].clip(0, image.shape[0] - 1), indices[..., 0].clip(0, image.shape[1] - 1)
    ]


def _score_quads(quads, box, image, gray):
    """Look for a pale rim and a table-coloured interior along all four edges."""
    directions = np.roll(quads, -1, axis=1) - quads
    edge = (
        quads[:, :, None, :]
        + np.linspace(0.04, 0.96, 32)[None, None, :, None] * directions[:, :, None]
    )
    toward = np.stack([directions[..., 1], -directions[..., 0]], axis=-1)
    toward /= np.maximum(np.linalg.norm(toward, axis=-1, keepdims=True), 1e-6)
    toward = toward[:, :, None, :]
    distance = cv2.distanceTransform(255 - cv2.Canny(gray, 36, 90), cv2.DIST_L2, 3)
    supports = (_take(distance, edge) < 2.7).mean(axis=2)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    grey = gray.astype(float)
    inner = _take(lab, edge + 5 * toward)
    inner_ref = _take(lab, edge + 11 * toward)
    outer = _take(lab, edge - 6 * toward)
    # Boundary paint lies on either side of the detected intensity edge.
    rim = np.maximum.reduce([_take(grey, edge + j * toward) for j in (-2, 0, 2)])
    peak = np.clip((rim - _take(grey, edge + 6 * toward)) / 55, 0, 1).mean(axis=2)
    change = np.clip(np.linalg.norm(outer - inner, axis=3) / 48, 0, 1).mean(axis=2)
    inner_stable = np.exp(-np.linalg.norm(inner - inner_ref, axis=3) / 30).mean(axis=2)
    dims = box[1] - box[0]
    bbox_error = (
        np.abs(quads.min(axis=1) - box[0]) / dims + np.abs(quads.max(axis=1) - box[1]) / dims
    ).sum(axis=1)
    edge_score = 0.43 * supports + 0.29 * peak + 0.19 * change + 0.09 * inner_stable
    return edge_score.mean(axis=1) + 0.12 * edge_score.min(axis=1) - 0.16 * bbox_error


def _proposals(image, box):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = _segments(gray, box)
    if len(lines) < 4:
        return []
    # Lines are oriented away from the box centre. Pair opposite borders, then
    # intersect two such pairs. Perspective permits non-parallel opposite edges.
    # Compare directions in a roughly square search region. A projected
    # corner can be much sharper than 20 degrees in a low oblique broadcast.
    span = box[1] - box[0]
    normals = lines[:, :2] * span
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    opposite = np.array(
        [
            (i, j)
            for i, j in combinations(range(len(lines)), 2)
            if normals[i] @ normals[j] < -0.67
        ],
        dtype=int,
    )
    if len(opposite) < 2:
        return []
    a, b = np.triu_indices(len(opposite), k=1)
    p, q = opposite[a], opposite[b]
    compatible = np.abs(np.sum(normals[p[:, 0]] * normals[q[:, 0]], axis=1)) < 0.93
    p, q = p[compatible], q[compatible]
    if len(p) == 0:
        return []
    cross = np.cross(lines[p[:, [0, 1, 1, 0]]], lines[q[:, [0, 0, 1, 1]]])
    good = (np.abs(cross[..., 2]) > max(.055, min(.2, .75 * span[1]/span[0]))).all(axis=1)
    quads = cross[good, :, :2] / cross[good, :, 2:]
    # Compare each extreme separately; the learned bounding box can be coarse.
    keep = (
        (np.abs(quads.min(axis=1) - box[0]) < span * [0.25, 0.35]).all(axis=1)
        & (np.abs(quads.max(axis=1) - box[1]) < span * [0.25, 0.35]).all(axis=1)
        & (np.ptp(quads, axis=1) > span * [0.65, 0.58]).all(axis=1)
    )
    quads = quads[keep]
    if not len(quads):
        return []
    dx = np.roll(quads, -1, axis=1) - quads
    bends = dx[:, :, 0] * np.roll(dx[:, :, 1], -1, axis=1) - dx[:, :, 1] * np.roll(
        dx[:, :, 0], -1, axis=1
    )
    quads = quads[(bends < 0).all(axis=1) | (bends > 0).all(axis=1)]
    # Align clockwise in world coordinates (negative signed area in the image).
    orient = np.sum(
        quads[:, :, 0] * np.roll(quads[:, :, 1], -1, axis=1)
        - quads[:, :, 1] * np.roll(quads[:, :, 0], -1, axis=1),
        axis=1,
    )
    quads[orient > 0] = quads[orient > 0, ::-1]
    if not len(quads):
        return []
    # Batch scoring bounds working memory on cluttered frames.
    scores = np.concatenate(
        [
            _score_quads(chunk, box, image, gray)
            for chunk in np.array_split(quads, (len(quads) - 1) // 400 + 1)
        ]
    )
    out = []
    for i in np.argsort(-scores):
        if scores[i] < 0.38:
            break
        quad = np.roll(quads[i], -np.argmin(quads[i, :, 0] + 0.03 * quads[i, :, 1]), axis=0)
        spacing = max(4.0, 0.08 * min(span))
        if all(np.max(np.linalg.norm(quad - other, axis=1)) > spacing for _, other in out):
            out.append((scores[i], quad))
        if len(out) == 14:
            break
    return out


def _marking_support(camera, origin, scale, gray):
    # White net tape crosses the width above Z=0; the singles/doubles
    # centre line runs across its perpendicular bisector on the tabletop.
    scores = []
    for a, b, offset in [
        ([-HALF_WIDTH - 0.10, 0, 0.1525], [HALF_WIDTH + 0.10, 0, 0.1525], 6.0),
        ([0, -HALF_LENGTH, 0], [0, HALF_LENGTH, 0], 4.0),
    ]:
        uv = (camera.project([a, b]) - origin) * scale
        line = uv[0] + np.linspace(0.03, 0.97, 55)[:, None] * (uv[1] - uv[0])
        delta = uv[1] - uv[0]
        normal = np.array([delta[1], -delta[0]]) / max(np.linalg.norm(delta), 1e-5)
        ridge = np.maximum.reduce([_take(gray, line + d * normal) for d in (-2, 0, 2)])
        sides = (_take(gray, line + offset * normal) + _take(gray, line - offset * normal)) * 0.5
        scores.append(float(np.clip((ridge - sides) / 32, 0, 1).mean()))
    return 0.65 * scores[0] + 0.35 * scores[1]


def _align_paint(camera, gray, origin, scale):
    """Refine rim, centre-line and net registration using local bright ridges."""
    # Centres of the 2 cm border lines.
    lateral, longitudinal = HALF_WIDTH - 0.010, HALF_LENGTH - 0.010
    corners = np.array([
        [-lateral, -longitudinal, 0], [lateral, -longitudinal, 0],
        [lateral, longitudinal, 0], [-lateral, longitudinal, 0],
    ])
    lines = list(zip(corners, np.roll(corners, -1, axis=0))) + [
        ([0, -longitudinal, 0], [0, longitudinal, 0]),
        ([-HALF_WIDTH, 0, 0.1525], [HALF_WIDTH, 0, 0.1525]),
    ]
    worlds, targets, normals = [], [], []
    radius = max(4, round(camera.width * scale * 0.0055))
    offsets = np.arange(-radius - 3, radius + 4)
    for a, b in lines:
        a, b = np.asarray(a), np.asarray(b)
        world = a + np.linspace(0.055, 0.945, 35)[:, None] * (b - a)
        uv = (camera.project(world) - origin) * scale
        delta = uv[-1] - uv[0]
        normal = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
        profile = _take(gray, uv[:, None, :] + offsets[None, :, None] * normal)
        profile = cv2.GaussianBlur(profile, (3, 1), 0.75)
        center = profile[:, 3:-3]
        contrast = center - (profile[:, :-6] + profile[:, 6:]) * 0.5
        locations = np.argmax(contrast - 0.38 * abs(offsets[3:-3]), axis=1)
        strengths = contrast[np.arange(len(uv)), locations]
        keep = strengths > 10
        if np.count_nonzero(keep) < 9:
            continue
        shift = offsets[3:-3][locations[keep]]
        worlds.extend(world[keep])
        targets.extend((uv[keep] + shift[:, None] * normal) / scale + origin)
        normals.extend([normal] * len(shift))
    if len(worlds) < 65:
        return camera
    world, target, normal = map(np.asarray, (worlds, targets, normals))
    rv = cv2.Rodrigues(camera.R)[0].ravel()
    initial = np.r_[rv, camera.translation, 0.0]

    def project(p, xyz):
        k = camera.K.copy()
        k[0, 0] = k[1, 1] = camera.K[0, 0] * np.exp(p[6])
        return cv2.projectPoints(xyz, p[:3], p[3:6], k, None)[0].reshape(-1, 2)

    def residual(p):
        # Point-to-line distance: features may slide along a long painted edge.
        dist = ((project(p, world) - target) * normal).sum(axis=1)
        prior = (project(p, WORLD_CORNERS) - camera.corners).ravel()
        return np.r_[scale * dist, 0.16 * scale * prior, 3 * p[6]]

    fit = least_squares(
        residual,
        initial,
        loss="soft_l1",
        f_scale=0.8,
        x_scale="jac",
        max_nfev=45,
        bounds=(np.r_[np.full(6, -np.inf), -0.6], np.r_[np.full(6, np.inf), 0.6]),
    )
    p = fit.x
    corners = project(p, WORLD_CORNERS)
    if (
        not fit.success
        or np.max(np.linalg.norm(corners - camera.corners, axis=1)) * scale > 2.8 * radius
    ):
        return camera
    k = camera.K.copy()
    k[0, 0] = k[1, 1] = camera.K[0, 0] * np.exp(p[6])
    refined = Camera(
        camera.width,
        camera.height,
        k,
        cv2.Rodrigues(p[:3])[0],
        p[3:6],
        corners,
        "auto",
        float(np.sqrt(np.mean(residual(p)[: len(world)] ** 2))) / scale,
    )
    return refined if refined.centre[2] > 0.1 else camera


def calibrate(frames, corners=None, table_box=None):
    """Fit the camera from BGR source frames of one fixed view.

    Manual corner order follows WORLD_CORNERS. The optional xyxy box is
    expressed in original pixels. It is used only to narrow the edge search.
    """
    if len(frames) == 0:
        raise CalibrationError("需要至少一张比赛画面。")
    height, width = frames[0].shape[:2]
    if corners is not None:
        return fit_camera(width, height, corners)
    if table_box is None:
        table_box = _table_box(frames)
    image, box, origin, scale = _working_image(frames, table_box)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    options = []
    for edge_score, quad in _proposals(image, box):
        for shift in (0, 1):
            uv = np.roll(quad, shift, axis=0) / scale + origin
            if uv[:2, 1].mean() < uv[2:, 1].mean():
                uv = np.roll(uv, 2, axis=0)
            try:
                camera = fit_camera(width, height, uv, source="auto")
            except CalibrationError:
                continue
            support = _marking_support(camera, origin, scale, gray)
            score = edge_score + 0.28 * support - min(0.25, camera.rms_px / (width * 0.020))
            options.append((score, camera))
    if not options or max(item[0] for item in options) < 0.73:
        raise CalibrationError("未找到足够清晰的球台边线，请手工选择四角。")
    return _align_paint(max(options, key=lambda item: item[0])[1], gray, origin, scale)
