"""Shared utilities for zero-leakage offline CV, error waterfall, and event review."""
from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def find_pp_train_data(override: str | Path | None = None) -> Path:
    """Locate pp_train_data directory across standard workspace layouts."""
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    candidates.extend([
        ROOT / "pp_train_data",
        ROOT.parent / "材料" / "pp_train_data",
        ROOT.parent / "pp_train_data",
    ])
    for cand in candidates:
        if (cand / "annotations").is_dir():
            return cand.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find pp_train_data/annotations. Searched: {searched}")


def ensure_cv2_stub() -> None:
    """Provide exact signed polygon distance if cv2 is absent in the Python env."""
    if "cv2" in sys.modules or importlib.util.find_spec("cv2") is not None:
        return

    def point_polygon_test(contour, pt, measure_dist):
        poly = np.asarray(contour, dtype=float).reshape(-1, 2)
        x, y = float(pt[0]), float(pt[1])
        n = len(poly)
        inside = False
        min_d = float("inf")
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1):
                inside = not inside
            if measure_dist:
                dx, dy = x2 - x1, y2 - y1
                t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy + 1e-12)))
                d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
                if d < min_d:
                    min_d = d
        if not measure_dist:
            return 1.0 if inside else -1.0
        return float(min_d if inside else -min_d)

    stub = types.ModuleType("cv2")
    stub.pointPolygonTest = point_polygon_test
    sys.modules["cv2"] = stub
