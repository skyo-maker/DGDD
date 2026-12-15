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

from .camera import Camera
from .flight import reconstruct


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


def evaluate(archive_path):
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
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(evaluate(parser.parse_args().archive), indent=2))
