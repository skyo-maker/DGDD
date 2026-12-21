"""Compare production fits with TT3D's measured trajectories using noisy 2-D input.

Run with python -m rally3d.geometry.benchmark path/to/tt3d_evaluation.zip
"""

import argparse
import ast
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .camera import Camera, HALF_WIDTH
from .flight import reconstruct
from ..watch import MAX_FRAME_STEP, measure_flight


def _camera(archive, view):
    cfg = {}
    for line in archive.read(f"data/evaluation/{view}.yaml").decode().splitlines():
        if line.strip():
            key, value = line.split(":", 1)
            cfg[key] = ast.literal_eval(value.strip())
    k = np.array([[cfg["f"], 0, cfg["w"] / 2], [0, cfg["f"], cfg["h"] / 2], [0, 0, 1.0]])
    return Camera(
        cfg["w"],
        cfg["h"],
        k,
        cv2.Rodrigues(np.array(cfg["rvec"]))[0],
        np.array(cfg["tvec"]),
        np.empty((0, 2)),
        "reference",
        0.0,
    )


def _image_contact(t, uv):
    """Find a single bounce on an already isolated stroke using only image coordinates."""
    best = None
    if len(t) < 6:
        return None
    for t0 in np.arange(t[2] + 0.001, t[-3], 0.002):
        left = np.minimum(t - t0, 0)
        right = np.maximum(t - t0, 0)
        design = np.column_stack([np.ones(len(t)), left, left**2, right, right**2])
        coeff = np.linalg.lstsq(design, uv, rcond=None)[0]
        error = np.sum((design @ coeff - uv) ** 2)
        if best is None or error < best[0]:
            best = (
                error,
                dict(frame=int(np.argmin(abs(t - t0))), t=t0, u=coeff[0, 0], v=coeff[0, 1]),
            )
    return best[1] if best else None


def _reference(t, xyz, ids):
    return measure_flight(dict(frame=i, t=t[i], x=xyz[i, 0], y=xyz[i, 1], z=xyz[i, 2])
                          for i in ids)


def _net_height(t, xyz):
    """Offline error analysis on isolated strokes only. Never stored in a replay."""
    for i, (a, b) in enumerate(zip(xyz, xyz[1:])):
        if not 0 < t[i + 1] - t[i] <= MAX_FRAME_STEP:
            continue
        if a[1] == 0 and i and 0 < t[i] - t[i - 1] <= MAX_FRAME_STEP:
            if xyz[i - 1, 1] * b[1] < 0 and abs(a[0]) <= HALF_WIDTH + .1525:
                return a[2]
        elif a[1] * b[1] < 0:
            x, _, z = a + (b - a) * (a[1] / (a[1] - b[1]))
            if abs(x) <= HALF_WIDTH + .1525:
                return z
    return None


def _absolute_errors(values):
    return dict(count=len(values), median=float(np.median(values)) if values else None,
                p90=float(np.percentile(values, 90)) if values else None)


def evaluate(archive_path, watch=False):
    """Report stroke coverage, frame coverage and per-stroke mean Euclidean errors."""
    reports = []
    with ZipFile(archive_path) as archive:
        for view in ["side", "oblique", "back"]:
            camera = _camera(archive, view)
            files = sorted(
                name
                for name in archive.namelist()
                if name.startswith(f"data/evaluation/{view}/") and name.endswith(".csv")
            )
            if not files:
                raise ValueError(f"Missing TT3D noisy {view} observations")
            errors, frame_count, pred_count = [], 0, 0
            speed_errors, net_errors = [], []
            for name in files:
                raw = archive.read(name)
                data = np.loadtxt(
                    io.BytesIO(raw), delimiter=",", skiprows=1, usecols=(0, 4, 5), ndmin=2
                )
                t, uv = data[:, 0], data[:, 1:]
                frame_count += len(t)
                anchor = _image_contact(t, uv)
                if anchor is None:
                    continue
                rows = [
                    dict(frame=i, t=row[0], u=row[1], v=row[2], confidence=1.0)
                    for i, row in enumerate(data)
                ]
                samples = reconstruct(camera, rows, [anchor])["samples"]
                if not samples:
                    continue
                truth = np.loadtxt(
                    io.BytesIO(raw), delimiter=",", skiprows=1, usecols=(1, 2, 3), ndmin=2
                )
                ids = [p["frame"] for p in samples]
                predicted = np.array([[p["x"], p["y"], p["z"]] for p in samples])
                errors.append(float(np.linalg.norm(predicted - truth[ids], axis=1).mean()) * 100)
                pred_count += len(samples)
                if watch:
                    # Speed must refer to the same time interval. For clearance
                    # compare each curve at its own crossing of the net plane.
                    estimate = measure_flight(samples)
                    reference = _reference(t, truth, ids)
                    if estimate["speed_kmh"] is not None and reference["speed_kmh"] is not None:
                        speed_errors.append(abs(estimate["speed_kmh"] - reference["speed_kmh"]))
                    # The net height and ball radius cancel in the difference.
                    actual, fitted = _net_height(t, truth), _net_height(t[ids], predicted)
                    if actual is not None and fitted is not None:
                        net_errors.append(abs(fitted - actual) * 100)
            reports.append(
                dict(
                    view=view,
                    strokes=len(files),
                    accepted_strokes=len(errors),
                    frames=frame_count,
                    estimated_frames=pred_count,
                    median_stroke_error_cm=float(np.median(errors)) if errors else None,
                    p90_stroke_error_cm=float(np.percentile(errors, 90)) if errors else None,
                )
            )
            if watch:
                reports[-1].update(speed_error_kmh=_absolute_errors(speed_errors),
                                   clearance_error_cm=_absolute_errors(net_errors))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--watch", action="store_true", help="Also compare mean speed and net clearance")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, watch=args.watch), indent=2))
