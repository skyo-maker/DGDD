"""Pinhole geometry in metres, relative to the centre of the tabletop."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


HALF_WIDTH = 1.525 / 2
HALF_LENGTH = 2.74 / 2
BALL_RADIUS = 0.020
WORLD_CORNERS = np.array(
    [
        [-HALF_WIDTH, -HALF_LENGTH, 0.0],
        [HALF_WIDTH, -HALF_LENGTH, 0.0],
        [HALF_WIDTH, HALF_LENGTH, 0.0],
        [-HALF_WIDTH, HALF_LENGTH, 0.0],
    ]
)


class CalibrationError(ValueError):
    """The image provides insufficient evidence for a single table pose."""


@dataclass
class Camera:
    width: int
    height: int
    K: np.ndarray
    R: np.ndarray
    translation: np.ndarray
    corners: np.ndarray
    source: str
    rms_px: float

    @property
    def centre(self):
        return -self.R.T @ self.translation

    def project(self, xyz):
        """Map one world point or an array of points to source video pixels."""
        camera = np.asarray(xyz, dtype=float) @ self.R.T + self.translation
        homogeneous = camera @ self.K.T
        return homogeneous[..., :2] / homogeneous[..., 2:]

    def intersect(self, uv, z=0.0):
        """Intersect forward image rays with a horizontal plane; NaN at the horizon."""
        uv = np.asarray(uv, dtype=float)
        pixels = np.concatenate([uv, np.ones((*uv.shape[:-1], 1))], axis=-1)
        ray = pixels @ np.linalg.inv(self.K).T @ self.R
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (z - self.centre[2]) / ray[..., 2:]
        distance = np.where(np.isfinite(distance) & (distance > 0), distance, np.nan)
        return self.centre + distance * ray

    def to_dict(self):
        return dict(
            width=self.width,
            height=self.height,
            K=self.K.tolist(),
            R=self.R.tolist(),
            translation=self.translation.tolist(),
            corners=self.corners.tolist(),
            source=self.source,
            rms_px=self.rms_px,
        )


def fit_camera(width, height, corners, source="manual"):
    """Fit pose and centred square-pixel focal length to ordered table corners."""
    uv = np.asarray(corners, dtype=np.float64)
    if uv.shape != (4, 2) or not np.isfinite(uv).all():
        raise CalibrationError("球台标定需要四个有限像素坐标。")
    poly = uv.astype(np.float32)
    if (
        not cv2.isContourConvex(poly)
        or cv2.contourArea(poly, oriented=True) >= 0
        or cv2.contourArea(poly) < 0.0007 * width * height
    ):
        raise CalibrationError("请按近端左、近端右、远端右、远端左标出同一球台的四个外角。")
    cx, cy = width / 2, height / 2

    def intrinsics(f):
        return np.array([[f, 0, cx], [0, f, cy], [0.0, 0.0, 1.0]])

    initial_f = 1.35 * width
    ok, rv, tv = cv2.solvePnP(WORLD_CORNERS, uv, intrinsics(initial_f), None)
    if not ok:
        raise CalibrationError("无法根据这四个角点计算相机位姿。")

    def residual(p):
        pixels, _ = cv2.projectPoints(
            WORLD_CORNERS, p[:3], p[3:6], intrinsics(width * np.exp(p[6])), None
        )
        # A soft focal prior stabilizes the almost-affine case of broadcast telephoto.
        return np.r_[(pixels.reshape(-1, 2) - uv).ravel(), 0.4 * (p[6] - np.log(1.35))]

    initial = np.r_[rv.ravel(), tv.ravel(), np.log(initial_f / width)]
    fit = least_squares(
        residual,
        initial,
        bounds=(np.r_[np.full(6, -np.inf), np.log(0.32)], np.r_[np.full(6, np.inf), np.log(10.0)]),
        x_scale="jac",
        max_nfev=180,
    )
    p = fit.x
    rotation = cv2.Rodrigues(p[:3])[0]
    rms = float(np.sqrt(np.mean(np.sum(residual(p)[:-1].reshape(-1, 2) ** 2, axis=1))))
    camera = Camera(
        width, height, intrinsics(width * np.exp(p[6])), rotation, p[3:6], uv, source, rms
    )
    if (
        not fit.success
        or camera.centre[2] < 0.1
        or camera.centre[2] > 55
        or rms > max(4.0, width * 0.009)
        or np.min((WORLD_CORNERS @ rotation.T + p[3:6])[:, 2]) <= 0
    ):
        raise CalibrationError("台角与标准球台尺寸不符，请复查四角或更换机位。")
    return camera
