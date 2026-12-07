"""NB32/NB33/NB34: 9-state soft Rally Grammar HMM decoder, missing-half rescue, and valid=false sub-classifier."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

RALLY_STATES = (
    "DEAD",
    "SERVE_TOSS",
    "BOUNCE_A",
    "HIT_A",
    "FLIGHT_A2B",
    "BOUNCE_B",
    "HIT_B",
    "FLIGHT_B2A",
    "INVALID_NET_EDGE",
)


@dataclass(frozen=True)
class GrammarCandidate:
    """Rich candidate descriptor consumed by NB32 Soft HMM & NB34 invalid classifier."""

    index: int
    score: float
    t0_equiv: float
    t0_native: float
    x: float
    y: float
    vx: float
    vy: float
    dx: float
    dy: float
    jump: float
    error: float
    poly_signed_dist: float | None = None


def _signed_poly_dist(polygon: np.ndarray | None, x: float, y: float) -> float | None:
    if polygon is None or len(polygon) < 3:
        return None
    if cv2 is not None and hasattr(cv2, "pointPolygonTest"):
        return float(cv2.pointPolygonTest(polygon, (float(x), float(y)), True))
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    n = len(poly)
    inside = False
    min_d = float("inf")
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1):
            inside = not inside
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy + 1e-12)))
        d = hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return float(min_d if inside else -min_d)


def assign_table_half(
    x: float,
    y: float,
    table_box: Sequence[float] | None,
    polygon: np.ndarray | None = None,
    pts: np.ndarray | None = None,
) -> tuple[str, float, float]:
    """Assign candidate `(x, y)` to half `"A"` or `"B"` plus normalized midline offset.

    Returns `(half_label, signed_offset_from_mid, half_span_px)`.
    Side-view tables split horizontally along `x`; head-on/diagonal split along `y`.
    """
    if polygon is not None and len(polygon) >= 3:
        poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
        x1, y1 = float(np.min(poly[:, 0])), float(np.min(poly[:, 1]))
        x2, y2 = float(np.max(poly[:, 0])), float(np.max(poly[:, 1]))
    elif table_box is not None:
        x1, y1, x2, y2 = float(table_box[0]), float(table_box[1]), float(table_box[2]), float(table_box[3])
    else:
        return ("A" if x < 960.0 else "B"), float(x - 960.0), 480.0

    w = max(20.0, x2 - x1)
    h = max(20.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    # Side-view vs head-on split axis selection
    split_x = (w / h) >= 1.45
    if pts is not None and len(pts) >= 6:
        vx_med = float(np.median(np.abs(np.diff(pts[:, 1]))))
        vy_med = float(np.median(np.abs(np.diff(pts[:, 2]))))
        if vx_med > 1.8 * max(1.0, vy_med):
            split_x = True

    if split_x:
        off = x - cx
        return ("A" if off <= 0.0 else "B"), float(off), 0.5 * w
    off = y - cy
    return ("A" if off >= 0.0 else "B"), float(off), 0.5 * h


def _max_traj_gap_between(pts: np.ndarray, t1: float, t2: float) -> float:
    if len(pts) < 2:
        return abs(t2 - t1)
    sub = pts[(pts[:, 0] >= min(t1, t2) - 0.5) & (pts[:, 0] <= max(t1, t2) + 0.5)]
    if len(sub) < 2:
        return abs(t2 - t1)
    return float(np.max(np.diff(sub[:, 0])))


def classify_invalid_event(
    cand: GrammarCandidate,
    prev_kept: GrammarCandidate | None,
    table_box: Sequence[float] | None,
    polygon: np.ndarray | None,
    pts: np.ndarray | None = None,
) -> dict[str, Any]:
    """NB34: Sub-classify net-cord, damped double-bounce, and outer table-edge valid=false interference."""
    half, mid_off, half_span = assign_table_half(cand.x, cand.y, table_box, polygon, pts)
    mid_norm = abs(mid_off) / max(20.0, half_span)
    sd = cand.poly_signed_dist if cand.poly_signed_dist is not None else _signed_poly_dist(polygon, cand.x, cand.y)

    vx_in, vy_in = cand.vx, cand.vy
    vx_out, vy_out = cand.vx + cand.dx, cand.vy + cand.dy
    spd_in = hypot(vx_in, vy_in)
    spd_out = hypot(vx_out, vy_out)
    vx_drop = (abs(vx_out) + 0.5) / max(1.0, abs(vx_in))

    # 1. Net-cord contact: directly near table midline with sudden horizontal slowdown or messy fit error
    net_logit = -3.2
    if mid_norm <= 0.14:
        net_logit += 2.2 * (1.0 - mid_norm / 0.14)
        if vx_drop < 0.55 and abs(vx_in) > 5.0:
            net_logit += 1.6
        if spd_out < 0.60 * max(1.0, spd_in):
            net_logit += 0.9
        if cand.error > 3.2:
            net_logit += 0.6
    net_prob = float(1.0 / (1.0 + exp(-np.clip(net_logit, -12.0, 12.0))))

    # 2. Damped double-bounce: shortly after an accepted bounce on the same half with weaker vertical impulse
    dbl_logit = -3.4
    if prev_kept is not None:
        prev_half, _, _ = assign_table_half(prev_kept.x, prev_kept.y, table_box, polygon, pts)
        dt = cand.t0_equiv - prev_kept.t0_equiv
        if half == prev_half and 4.5 <= dt <= 18.0:
            imp_ratio = cand.jump / max(1.0, prev_kept.jump)
            if imp_ratio < 0.62 and cand.jump < 26.0 and abs(vy_out) < 12.0:
                dbl_logit += 4.2 + 2.5 * (0.62 - imp_ratio)
    double_prob = float(1.0 / (1.0 + exp(-np.clip(dbl_logit, -12.0, 12.0))))

    # 3. Outer edge graze: outside table polygon with large lateral deflection relative to vertical impulse
    edge_logit = -3.6
    if sd is not None and sd < -1.5:
        edge_logit += 1.4 * min(3.0, (-sd) / 5.0)
        if abs(cand.dx) > 0.32 * max(1.0, cand.jump):
            edge_logit += 1.5
        if cand.error > 3.5:
            edge_logit += 0.7
    edge_prob = float(1.0 / (1.0 + exp(-np.clip(edge_logit, -12.0, 12.0))))

    max_p = max(net_prob, double_prob, edge_prob)
    if net_prob == max_p:
        itype = "net_cord"
    elif double_prob == max_p:
        itype = "double_bounce"
    else:
        itype = "table_edge"

    return {
        "is_invalid_prob": float(max_p),
        "invalid_type": itype,
        "net_prob": net_prob,
        "double_bounce_prob": double_prob,
        "edge_prob": edge_prob,
    }


def decode_rally_grammar(
    candidates: Sequence[GrammarCandidate],
    pts: np.ndarray,
    table_observations: Sequence[tuple[int, Any]] | None,
    polygon: np.ndarray | None,
    polygon_box: Sequence[float] | None,
    cfg: dict,
    local_box_fn: Callable[[Any, float], Any] | None = None,
) -> tuple[list[GrammarCandidate], list[dict[str, Any]]]:
    """NB32 + NB34: Decode sorted candidates through 9-state conditional soft rally HMM.

    - Suppresses same-side trailing racket strikes `BOUNCE_X -> HIT_X` occurring within `2.5..7.5`
      frames and `<= 160 px` of a stronger accepted bounce with continuous ball tracking.
    - Preserves cross-rally or occluded same-side sequences whenever `dt > 7.5` frames or `gap >= 6`.
    - Optionally applies NB34 `valid=false` sub-classifier suppression when enabled.
    """
    if not candidates:
        return [], []

    ordered = sorted(candidates, key=lambda c: c.t0_equiv)
    same_side_hit_dt = float(cfg.get("grammar_same_side_hit_max_dt", 7.5))
    same_side_hit_dist = float(cfg.get("grammar_same_side_hit_max_dist", 170.0))
    same_side_override_ratio = float(cfg.get("grammar_same_side_override_ratio", 1.75))
    use_invalid_clf = bool(cfg.get("use_invalid_subclassifier", False))
    invalid_veto_th = float(cfg.get("invalid_veto_thresh", 0.78))

    kept: list[GrammarCandidate] = []
    decisions: list[dict[str, Any]] = []

    for idx, cand in enumerate(ordered):
        tbox = local_box_fn(table_observations, cand.t0_native) if (local_box_fn and table_observations) else polygon_box
        half, mid_off, half_span = assign_table_half(cand.x, cand.y, tbox, polygon, pts)
        prev = kept[-1] if kept else None

        inv_info = classify_invalid_event(cand, prev, tbox, polygon, pts)
        state = f"BOUNCE_{half}"
        keep = True
        reason = "accept"

        # Soft rally grammar transition check against previous kept bounce
        if prev is not None:
            prev_tbox = local_box_fn(table_observations, prev.t0_native) if (local_box_fn and table_observations) else polygon_box
            prev_half, _, _ = assign_table_half(prev.x, prev.y, prev_tbox, polygon, pts)
            dt = cand.t0_equiv - prev.t0_equiv
            dist = hypot(cand.x - prev.x, cand.y - prev.y)
            max_gap = _max_traj_gap_between(pts, prev.t0_equiv, cand.t0_equiv)

            # Same-side immediate trailing event without trajectory occlusion -> HIT_X (e.g., v000037:f=38)
            if half == prev_half and 2.0 <= dt <= same_side_hit_dt and dist <= same_side_hit_dist and max_gap < 6.0:
                if cand.score <= same_side_override_ratio * prev.score:
                    keep = False
                    state = f"HIT_{half}"
                    reason = "same_side_trailing_hit"
                else:
                    # Current peak is much cleaner/stronger than previous peak: replace previous peak as true bounce
                    decisions[-1]["kept"] = False
                    decisions[-1]["state"] = f"PRE_{half}_REPLACED"
                    kept.pop()
                    reason = "replaced_weaker_same_side"

        if keep and use_invalid_clf and inv_info["is_invalid_prob"] >= invalid_veto_th:
            keep = False
            state = "INVALID_NET_EDGE"
            reason = f"invalid_{inv_info['invalid_type']}"

        if keep:
            kept.append(cand)

        decisions.append({
            "index": cand.index,
            "t0_equiv": cand.t0_equiv,
            "half": half,
            "state": state,
            "kept": keep,
            "reason": reason,
            **inv_info,
        })

    return kept, decisions


def grammar_missing_half_rescue(
    kept: Sequence[GrammarCandidate],
    pts: np.ndarray,
    table_observations: Sequence[tuple[int, Any]] | None,
    polygon: np.ndarray | None,
    polygon_box: Sequence[float] | None,
    gravity: float,
    fps: float,
    timestamps: Any,
    cfg: dict,
    local_box_fn: Callable[[Any, float], Any],
    solve_window_fn: Callable[..., tuple[np.ndarray, float, tuple[float, float]]],
    equiv_to_native_fn: Callable[[float, float, Any], float],
    passes_geom_fn: Callable[..., bool],
) -> list[GrammarCandidate]:
    """NB33: Recover weak-impulse / tight-fit missing opposite-half bounces between two same-half bounces."""
    if len(kept) < 2 or len(pts) < 6:
        return list(kept)

    min_gap_dt = float(cfg.get("rescue_min_rally_dt", 14.0))
    max_gap_dt = float(cfg.get("rescue_max_rally_dt", 68.0))
    rescue_min_jump = float(cfg.get("rescue_min_vertical_impulse", 9.0))
    rescue_max_err = float(cfg.get("rescue_max_fit_error", 7.2))
    rescue_poly_margin = float(cfg.get("rescue_polygon_margin", 8.0))
    ridge = float(cfg.get("gravity_regularization", 4.0))

    rescued: list[GrammarCandidate] = list(kept)
    ordered = sorted(kept, key=lambda c: c.t0_equiv)

    for b1, b2 in zip(ordered, ordered[1:]):
        dt_span = b2.t0_equiv - b1.t0_equiv
        if not (min_gap_dt <= dt_span <= max_gap_dt):
            continue
        tbox1 = local_box_fn(table_observations, b1.t0_native) if table_observations else polygon_box
        tbox2 = local_box_fn(table_observations, b2.t0_native) if table_observations else polygon_box
        h1, _, _ = assign_table_half(b1.x, b1.y, tbox1, polygon, pts)
        h2, _, _ = assign_table_half(b2.x, b2.y, tbox2, polygon, pts)
        if h1 != h2:
            continue

        expected_half = "B" if h1 == "A" else "A"
        t_lo = b1.t0_equiv + 4.0
        t_hi = b2.t0_equiv - 4.0
        best_cand: GrammarCandidate | None = None

        for t0 in np.arange(t_lo, t_hi, 0.25):
            if any(abs(float(t0) - c.t0_equiv) < 3.5 for c in rescued):
                continue
            nearby = pts[np.abs(pts[:, 0] - t0) <= 3.0]
            t = nearby[:, 0] - t0
            if len(t) < 5 or np.count_nonzero(t < 0) < 2 or np.count_nonzero(t > 0) < 2:
                continue
            fit, err, (q_pre, q_post) = solve_window_fn(
                nearby, float(t0), ridge, gravity, False, 0.65, 3.0, 3, 4.0, use_asym_curv=False,
            )
            if err > rescue_max_err:
                continue
            vx, vy = float(fit[1, 0]), float(fit[1, 1])
            dx, dy = float(fit[2, 0]), float(fit[2, 1])
            x, y = float(fit[0, 0]), float(fit[0, 1])
            jump = -dy
            if jump < rescue_min_jump or abs(dx) > 0.55 * jump:
                continue
            # Must flip from downward approach (vy > 0.5) to upward rebound (vy + dy < -1.0)
            if not (vy > 0.5 and (vy + dy) < -1.0 and -0.8 <= q_pre <= 6.0 and -0.8 <= q_post <= 6.0):
                continue
            t_nat = equiv_to_native_fn(float(t0), fps, timestamps)
            if not passes_geom_fn(x, y, t_nat, table_observations, polygon, polygon_box, rescue_poly_margin):
                continue
            tbox_c = local_box_fn(table_observations, t_nat) if table_observations else polygon_box
            hc, _, _ = assign_table_half(x, y, tbox_c, polygon, pts)
            if hc != expected_half:
                continue
            score = float(jump / (1.0 + err))
            if best_cand is None or score > best_cand.score:
                best_cand = GrammarCandidate(
                    index=-1,
                    score=score,
                    t0_equiv=float(t0),
                    t0_native=float(t_nat),
                    x=x,
                    y=y,
                    vx=vx,
                    vy=vy,
                    dx=dx,
                    dy=dy,
                    jump=jump,
                    error=float(err),
                    poly_signed_dist=_signed_poly_dist(polygon, x, y),
                )
        if best_cand is not None:
            rescued.append(best_cand)

    rescued.sort(key=lambda c: c.t0_equiv)
    return rescued
