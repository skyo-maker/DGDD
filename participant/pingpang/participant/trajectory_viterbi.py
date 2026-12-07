"""NB10/NB11/NB12: Static distractor suppression, 2nd-order Viterbi tracking, and DP bridge proposals."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import hypot
import numpy as np


@dataclass(frozen=True)
class BallPoint:
    frame_id: int
    x: float
    y: float
    confidence: float


def build_static_distractor_map(observations, cell_px: float = 6.0,
                                min_static_frames: int = 8,
                                min_conf: float = 0.35) -> set[tuple[int, int]]:
    """NB11: Identify static bright spots (ball bowls, PiP corners, lamp reflections)."""
    if not observations or cell_px <= 0:
        return set()
    cell_frames: dict[tuple[int, int], set[int]] = defaultdict(set)
    for fid, ch_list in observations.items():
        for _, candidates in ch_list:
            for p in candidates:
                if len(p) >= 3 and float(p[2]) >= min_conf:
                    gx = int(round(float(p[0]) / cell_px))
                    gy = int(round(float(p[1]) / cell_px))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            cell_frames[(gx + dx, gy + dy)].add(int(fid))
    return {cell for cell, fids in cell_frames.items() if len(fids) > min_static_frames}


def is_static_distractor(x: float, y: float, distractor_cells: set[tuple[int, int]],
                         cell_px: float = 6.0) -> bool:
    if not distractor_cells or cell_px <= 0:
        return False
    gx = int(round(float(x) / cell_px))
    gy = int(round(float(y) / cell_px))
    return (gx, gy) in distractor_cells


def _cluster_frame_candidates(ch_list, min_conf: float = 0.55,
                              top_k: int = 5,
                              distractor_cells: set[tuple[int, int]] | None = None,
                              cell_px: float = 6.0,
                              distractor_penalty: float = 0.15) -> list[tuple[float, float, float, float]]:
    """Cluster channel detections within 22px and return Top-K (x, y, score, max_conf)."""
    candidates = [(c, np.asarray(p, dtype=float)) for c, pp in sorted(ch_list)
                  for p in pp if float(p[2]) > min_conf]
    if not candidates:
        return []
    options = []
    for _, p in candidates:
        near = [(c, q) for c, q in candidates if np.linalg.norm(p[:2] - q[:2]) < 22.0]
        weights = np.asarray([(1.5 if c == 1 else 1.0) * q[2] for c, q in near], dtype=float)
        pos = np.average([q[:2] for _, q in near], axis=0, weights=weights)
        wsum = float(weights.sum())
        max_c = float(max(q[2] for _, q in near))
        if distractor_cells and is_static_distractor(pos[0], pos[1], distractor_cells, cell_px):
            wsum *= distractor_penalty
            max_c *= 0.5
        options.append((wsum, float(pos[0]), float(pos[1]), max_c))
    options.sort(key=lambda item: -item[0])
    kept: list[tuple[float, float, float, float]] = []
    for wsum, x, y, max_c in options:
        if any(hypot(x - kx, y - ky) < 22.0 for kx, ky, _, _ in kept):
            continue
        kept.append((x, y, wsum, max_c))
        if len(kept) >= top_k:
            break
    return kept


def _huber(r: float, delta: float) -> float:
    if r <= delta:
        return 0.5 * r * r / max(delta, 1e-6)
    return r - 0.5 * delta


def reconstruct_viterbi_trajectory(observations, n_frames: int,
                                   config: dict | None = None) -> list[BallPoint]:
    """NB10: Top-K multi-hypothesis 2nd-order ballistic Viterbi trajectory reconstruction."""
    cfg = config or {}
    min_cand_conf = float(cfg.get("viterbi_min_cand_conf", 0.55))
    top_k = int(cfg.get("viterbi_top_k", 5))
    max_gap = int(cfg.get("viterbi_max_gap", 6))
    max_speed = float(cfg.get("viterbi_max_speed_px", 180.0))
    lambda_acc = float(cfg.get("viterbi_lambda_acc", 0.02))
    huber_delta = float(cfg.get("viterbi_huber_delta", 40.0))
    gap_penalty = float(cfg.get("viterbi_gap_penalty", 4.0))
    start_penalty = float(cfg.get("viterbi_start_penalty", 1.2))
    g_prior = float(cfg.get("viterbi_gravity_prior", 2.5))
    emit_scale = float(cfg.get("viterbi_emit_scale", 2.0))
    use_distractor = bool(cfg.get("use_static_distractor_map", True))
    cell_px = float(cfg.get("static_distractor_cell_px", 6.0))
    min_static_frames = int(cfg.get("static_distractor_min_frames", 8))
    distractor_penalty = float(cfg.get("static_distractor_penalty", 0.15))

    distractor_cells = (
        build_static_distractor_map(observations, cell_px=cell_px, min_static_frames=min_static_frames)
        if use_distractor else set()
    )

    frame_cands: dict[int, list[tuple[float, float, float, float]]] = {}
    for fid in sorted(observations):
        if 0 <= fid < n_frames:
            clustered = _cluster_frame_candidates(
                observations[fid],
                min_conf=min_cand_conf,
                top_k=top_k,
                distractor_cells=distractor_cells,
                cell_px=cell_px,
                distractor_penalty=distractor_penalty,
            )
            if clustered:
                frame_cands[int(fid)] = clustered

    if not frame_cands:
        return []

    active_fids = sorted(frame_cands)
    # dp[fid][k] = (total_score, prev_fid_or_None, prev_k_or_None, vx, vy)
    dp: dict[int, list[tuple[float, int | None, int | None, float, float]]] = {}
    best_end: tuple[float, int, int] = (-1e18, active_fids[0], 0)

    for idx, fid in enumerate(active_fids):
        cands = frame_cands[fid]
        cur_states: list[tuple[float, int | None, int | None, float, float]] = []
        for k, (x, y, raw_score, conf) in enumerate(cands):
            emit = emit_scale * min(raw_score, 3.5)
            best_score = emit - start_penalty
            best_prev_f: int | None = None
            best_prev_k: int | None = None
            best_vx = 0.0
            best_vy = 0.0

            # Look back at predecessor frames within max_gap
            for pidx in range(idx - 1, -1, -1):
                pf = active_fids[pidx]
                dt = fid - pf
                if dt > max_gap:
                    break
                p_cands = frame_cands[pf]
                p_dp = dp[pf]
                for pk, (px, py, _, _) in enumerate(p_cands):
                    dist = hypot(x - px, y - py)
                    if dist > max_speed * dt:
                        continue
                    pscore, ppf, _, pvx, pvy = p_dp[pk]
                    if ppf is None:
                        trans = 0.015 * dist + gap_penalty * (dt - 1)
                    else:
                        pred_x = px + pvx * dt
                        pred_y = py + pvy * dt + 0.5 * g_prior * dt * dt
                        res = hypot(x - pred_x, y - pred_y)
                        trans = lambda_acc * _huber(res, huber_delta) + gap_penalty * (dt - 1)
                    cand_total = pscore + emit - trans
                    if cand_total > best_score:
                        best_score = cand_total
                        best_prev_f = pf
                        best_prev_k = pk
                        best_vx = (x - px) / dt
                        best_vy = (y - py) / dt

            cur_states.append((best_score, best_prev_f, best_prev_k, best_vx, best_vy))
            if best_score > best_end[0]:
                best_end = (best_score, fid, k)
        dp[fid] = cur_states

    # Backtrack all non-overlapping sub-trajectories if video has multiple rallies,
    # or follow DP links from every optimal terminal segment.
    # First backtrack from the global best node, then check if earlier disconnected
    # segments exist before start or after end.
    selected: dict[int, BallPoint] = {}

    def _trace_from(end_fid: int, end_k: int) -> list[int]:
        traced = []
        cf: int | None = end_fid
        ck: int | None = end_k
        while cf is not None and ck is not None:
            x, y, _, conf = frame_cands[cf][ck]
            selected[cf] = BallPoint(cf, x, y, conf)
            traced.append(cf)
            _, pf, pk, _, _ = dp[cf][ck]
            cf, ck = pf, pk
        return traced

    _trace_from(best_end[1], best_end[2])
    # Also recover any separate rally segments outside [min_selected, max_selected]
    if selected:
        # Greedily collect best disconnected segments (separated by > max_gap)
        remaining_fids = [f for f in active_fids if f not in selected]
        while remaining_fids:
            # Find highest-scoring node among frames separated by > max_gap from all selected
            candidates_rem = [
                (dp[f][k][0], f, k)
                for f in remaining_fids
                if all(abs(f - sf) > max_gap for sf in selected)
                for k in range(len(frame_cands[f]))
            ]
            if not candidates_rem:
                break
            sc, rf, rk = max(candidates_rem, key=lambda it: it[0])
            if sc <= 0.0:
                break
            traced = _trace_from(rf, rk)
            traced_set = set(traced)
            remaining_fids = [f for f in remaining_fids if f not in traced_set]

    return [selected[f] for f in sorted(selected)]


def _fit_quad_segment(sub: np.ndarray, ridge: float, gravity: float) -> tuple[np.ndarray, float]:
    """Fit x(t), y(t) quadratic polynomials on sub = [[frame_id, x, y, ...], ...]."""
    t0 = float(sub[0, 0])
    t = sub[:, 0] - t0
    xy = sub[:, 1:3]
    design = np.column_stack([np.ones_like(t), t, t * t])
    ata = design.T @ design
    ata[2, 2] += ridge * ridge
    atb = design.T @ xy
    atb[2, 1] += (ridge * ridge) * gravity
    try:
        coef = np.linalg.solve(ata, atb)
    except np.linalg.LinAlgError:
        aug = np.vstack([design, [0.0, 0.0, ridge]])
        tgt = np.vstack([xy, [0.0, ridge * gravity]])
        coef = np.linalg.lstsq(aug, tgt, rcond=None)[0]
    err = float(np.sum((design @ coef - xy) ** 2))
    return coef, err


def _eval_quad(coef: np.ndarray, t0: float, t: float) -> tuple[float, float, float, float]:
    dt = t - t0
    x = float(coef[0, 0] + coef[1, 0] * dt + coef[2, 0] * dt * dt)
    y = float(coef[0, 1] + coef[1, 1] * dt + coef[2, 1] * dt * dt)
    vx = float(coef[1, 0] + 2.0 * coef[2, 0] * dt)
    vy = float(coef[1, 1] + 2.0 * coef[2, 1] * dt)
    return x, y, vx, vy


def detect_dp_bridge_proposals(pts: np.ndarray, gravity: float, n_frames: int,
                               config: dict | None = None) -> list[tuple[float, float, float, float]]:
    """NB12: Global quadratic DP segmentation + 1-5 frame occlusion intersection bridging.

    Returns candidate tuples (score, t0, x, y) in 1080p coordinates.
    """
    cfg = config or {}
    if len(pts) < 6:
        return []
    ridge = float(cfg.get("gravity_regularization", 4.0))
    seg_penalty = float(cfg.get("dp_seg_penalty", 140.0))
    min_seg = int(cfg.get("dp_min_seg_len", 3))
    max_seg = int(cfg.get("dp_max_seg_len", 30))
    min_jump = float(cfg.get("dp_bridge_min_jump", cfg.get("min_vertical_impulse", 15.0)))
    max_gap_bridge = int(cfg.get("dp_bridge_max_gap", 5))
    max_bridge_dist = float(cfg.get("dp_bridge_max_xy_dist", 35.0))
    max_vy_out = float(cfg.get("max_post_contact_vy", 25.0))

    # Split into continuous rally chunks (breaks > 12 frames)
    chunks: list[np.ndarray] = []
    start_i = 0
    for i in range(1, len(pts)):
        if pts[i, 0] - pts[i - 1, 0] > 12.0:
            if i - start_i >= 6:
                chunks.append(pts[start_i:i])
            start_i = i
    if len(pts) - start_i >= 6:
        chunks.append(pts[start_i:])

    proposals: list[tuple[float, float, float, float]] = []
    for chunk in chunks:
        m = len(chunk)
        dp_cost = [float("inf")] * (m + 1)
        dp_prev = [-1] * (m + 1)
        dp_coef: dict[tuple[int, int], np.ndarray] = {}
        dp_cost[0] = 0.0

        for j in range(min_seg, m + 1):
            i_lo = max(0, j - max_seg)
            for i in range(i_lo, j - min_seg + 1):
                if dp_cost[i] >= float("inf"):
                    continue
                coef, sse = _fit_quad_segment(chunk[i:j], ridge, gravity)
                c = dp_cost[i] + sse + seg_penalty
                if c < dp_cost[j]:
                    dp_cost[j] = c
                    dp_prev[j] = i
                    dp_coef[(i, j)] = coef

        # Backtrack segments
        segs: list[tuple[int, int, np.ndarray]] = []
        cur = m
        while cur > 0 and dp_prev[cur] >= 0:
            prev = dp_prev[cur]
            segs.append((prev, cur, dp_coef[(prev, cur)]))
            cur = prev
        segs.reverse()

        # Check consecutive segments separated by 1..max_gap_bridge missing frames
        for (i1, j1, c1), (i2, j2, c2) in zip(segs, segs[1:]):
            f_left = float(chunk[j1 - 1, 0])
            f_right = float(chunk[i2, 0])
            gap = f_right - f_left
            if not (1.5 <= gap <= max_gap_bridge + 1.0):
                continue
            t0_l = float(chunk[i1, 0])
            t0_r = float(chunk[i2, 0])
            # Search fine grid in (f_left, f_right) for closest 2D intersection of the two parabolas
            best = None
            for t_cand in np.arange(f_left + 0.25, f_right, 0.25):
                xl, yl, vxl, vyl = _eval_quad(c1, t0_l, float(t_cand))
                xr, yr, vxr, vyr = _eval_quad(c2, t0_r, float(t_cand))
                d = hypot(xl - xr, yl - yr)
                if best is None or d < best[0]:
                    best = (d, float(t_cand), 0.5 * (xl + xr), 0.5 * (yl + yr), vxl, vyl, vxr, vyr)
            if best is None:
                continue
            d, t_cand, x, y, vxl, vyl, vxr, vyr = best
            if d > max_bridge_dist:
                continue
            jump = vyl - vyr
            if jump < min_jump or vyl < -8.0 or vyr > max_vy_out:
                continue
            if abs(vxr - vxl) > 0.5 * jump:
                continue
            if vxl * vxr < 0 and min(abs(vxl), abs(vxr)) > 8.0:
                continue
            if not (0.0 <= x < 1920.0 and 0.0 <= y < 1080.0 and 1.0 <= t_cand < n_frames - 1):
                continue
            proposals.append((float(jump / (1.0 + d * 0.25)), t_cand, x, y))

    return proposals
