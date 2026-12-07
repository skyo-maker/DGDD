"""Contact inference from temporally voted trajectories and table geometry.

A contact is a downward discontinuity of vertical image velocity; perspective
means it need not be a y maximum. A regularized shared quadratic term models
smooth flight without inventing arbitrary curvature from five observations.
"""
from __future__ import annotations
from math import ceil, floor, hypot, isfinite, log, nextafter
import cv2
import numpy as np
from core.types import Landing
from .table_detector import local_box
from .trajectory_viterbi import BallPoint, detect_dp_bridge_proposals
from .player_context import (
    ClosedSetPlayerTracker,
    extract_player_context_features,
    infer_dominant_hands,
    is_context_serve_toss,
)
from .event_classifier import extract_contact_patch_stack
from .audio_verifier import AudioVerifier
from .inpaint_net import load_inpaint_model, physics_inpaint_short_gaps
from .rally_grammar import (
    GrammarCandidate,
    _signed_poly_dist,
    decode_rally_grammar,
    grammar_missing_half_rescue,
)
from .ensemble_fusion import EventProposal, wbf_1d_events
from .robustness_p3 import (
    adapt_doubles_config,
    apply_contact_spatial_alignment,
    glare_gate_points,
    split_dead_ball_chunks,
)



def vote_trajectory(observations, n_frames):
    """Fuse spatial agreement of predictions for the same original frame."""
    result = []
    for fid in sorted(observations):
        if not 0 <= fid < n_frames:
            continue
        candidates = [(c, np.asarray(p)) for c, pp in sorted(observations[fid])
                      for p in pp if p[2] > .55]
        if not candidates:
            continue
        options = []
        for _, p in candidates:
            near = [(c, q) for c, q in candidates if np.linalg.norm(p[:2] - q[:2]) < 22]
            weights = np.asarray([(1.5 if c == 1 else 1) * q[2] for c, q in near])
            pos = np.average([q[:2] for _, q in near], axis=0, weights=weights)
            options.append((float(weights.sum()), pos, max(q[2] for _, q in near)))
        _, pos, confidence = max(options, key=lambda item: item[0])
        result.append(BallPoint(fid, float(pos[0]), float(pos[1]), float(confidence)))
    return result


def clean_trajectory_outliers(pts: np.ndarray, max_dev: float = 90.0,
                              ratio_th: float = 2.5) -> np.ndarray:
    """Remove isolated single-frame teleportation spikes before ballistic fitting."""
    if max_dev <= 0 or len(pts) < 3:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    for i in range(1, len(pts) - 1):
        f0, x0, y0 = pts[i - 1, :3]
        f1, x1, y1 = pts[i, :3]
        f2, x2, y2 = pts[i + 1, :3]
        dt = f2 - f0
        if dt <= 0 or dt > 4:
            continue
        alpha = (f1 - f0) / dt
        ix = x0 + alpha * (x2 - x0)
        iy = y0 + alpha * (y2 - y0)
        dev = hypot(x1 - ix, y1 - iy)
        d01 = hypot(x1 - x0, y1 - y0)
        d12 = hypot(x2 - x1, y2 - y1)
        d02 = hypot(x2 - x0, y2 - y0)
        if dev > max_dev and min(d01, d12) > max_dev and (d01 + d12) > ratio_th * max(d02, 20.0):
            keep[i] = False
    return pts[keep]


def sanitize_and_dedup_events(events: list[Landing], width: int | float,
                               height: int | float, n_frames: int,
                               scores: list[float] | None = None,
                               frame_tol: int = 1,
                               dist_tol: float = 50.0) -> list[Landing]:
    """Clamp coordinates to [0, nextafter(W/H, 0)), drop invalid items, and deduplicate neighbors."""
    if width <= 0 or height <= 0 or n_frames <= 0 or not events:
        return []
    max_x = nextafter(float(width), 0.0)
    max_y = nextafter(float(height), 0.0)
    valid_items: list[tuple[float, int, Landing]] = []
    for idx, ev in enumerate(events):
        fid = int(ev.frame_id)
        x = float(ev.x)
        y = float(ev.y)
        if not (0 <= fid < n_frames and isfinite(x) and isfinite(y)):
            continue
        cx = min(max(0.0, x), max_x)
        cy = min(max(0.0, y), max_y)
        sc = float(scores[idx]) if scores is not None else float(-idx)
        valid_items.append((sc, idx, Landing(fid, cx, cy)))
    if not valid_items:
        return []
    if scores is not None:
        ordered = sorted(valid_items, key=lambda item: (-item[0], item[1]))
    else:
        ordered = valid_items
    kept: list[tuple[int, Landing]] = []
    for _, idx, ev in ordered:
        if any(abs(ev.frame_id - old.frame_id) <= frame_tol
               and hypot(ev.x - old.x, ev.y - old.y) <= dist_tol
               for _, old in kept):
            continue
        kept.append((idx, ev))
    kept.sort(key=lambda item: (item[1].frame_id, item[1].x, item[1].y, item[0]))
    return [ev for _, ev in kept]


def _quantize_frame(t: float, mode: str = 'ceil', delta: float = 0.0) -> int:
    if mode == 'round_delta':
        return int(floor(t + delta + 0.5))
    return int(ceil(t))


def fit_perspective_gravity(pts: np.ndarray) -> tuple[float, float, float]:
    """NB13: Fit linear perspective gravity g_img(y) = alpha * y + beta from 3-frame arcs."""
    samples_y = []
    samples_g = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        dt1 = b[0] - a[0]
        dt2 = c[0] - b[0]
        if abs(dt1 - 1.0) <= 0.15 and abs(dt2 - 1.0) <= 0.15:
            g_est = 0.5 * (c[2] - 2.0 * b[2] + a[2])
            if 0.2 <= g_est <= 6.0:
                samples_y.append(float(b[2]))
                samples_g.append(float(g_est))
    if not samples_g:
        return 0.0, 1.5, 1.5
    g_med = max(0.5, float(np.median(samples_g)))
    if len(samples_g) < 6:
        return 0.0, g_med, g_med
    sy = np.asarray(samples_y, dtype=float)
    sg = np.asarray(samples_g, dtype=float)
    if float(np.ptp(sy)) < 40.0:
        return 0.0, g_med, g_med
    # Keep airborne samples close to median to avoid bounce spikes
    keep = np.abs(sg - g_med) <= 1.2
    if np.count_nonzero(keep) < 6 or float(np.ptp(sy[keep])) < 40.0:
        return 0.0, g_med, g_med
    design = np.column_stack([sy[keep], np.ones(np.count_nonzero(keep), dtype=float)])
    alpha, beta = np.linalg.lstsq(design, sg[keep], rcond=None)[0]
    return float(alpha), float(beta), g_med


def _to_equiv_frames(frame_ids: np.ndarray, fps: float, timestamps: list[float] | np.ndarray | None) -> np.ndarray:
    """NB14: Map native frame indices to 25fps-equivalent physical time units."""
    if timestamps is not None and len(timestamps) > 0:
        ts = np.asarray(timestamps, dtype=float)
        t0 = ts[0]
        idx = np.clip(np.rint(frame_ids).astype(int), 0, len(ts) - 1)
        return (ts[idx] - t0) * 25.0
    if fps > 0 and abs(fps - 25.0) > 1e-3:
        return frame_ids * (25.0 / float(fps))
    return frame_ids


def _equiv_to_native_t(u: float, fps: float, timestamps: list[float] | np.ndarray | None) -> float:
    """NB14: Map 25fps-equivalent time back to native frame index space."""
    if timestamps is not None and len(timestamps) > 1:
        ts = np.asarray(timestamps, dtype=float)
        target_s = ts[0] + u / 25.0
        return float(np.interp(target_s, ts, np.arange(len(ts), dtype=float)))
    if fps > 0 and abs(fps - 25.0) > 1e-3:
        return u * (float(fps) / 25.0)
    return u


def _select_window_points(pts: np.ndarray, t0: float, use_adaptive: bool,
                          window: float, k_side_max: int,
                          max_side_span: float, min_side_points: int,
                          min_total_points: int) -> np.ndarray:
    nearby = pts[np.abs(pts[:, 0] - t0) <= window]
    if not use_adaptive:
        return nearby
    t = nearby[:, 0] - t0
    if (len(t) >= min_total_points
            and np.count_nonzero(t < 0) >= min_side_points
            and np.count_nonzero(t > 0) >= min_side_points):
        return nearby
    f = pts[:, 0]
    left = pts[(f < t0) & ((t0 - f) <= max_side_span)]
    mid = pts[f == t0]
    right = pts[(f > t0) & ((f - t0) <= max_side_span)]
    parts = [p for p in (left[-k_side_max:], mid, right[:k_side_max]) if len(p) > 0]
    return np.vstack(parts) if parts else np.empty((0, pts.shape[1]), dtype=float)


def _solve_window_fit(sub_pts: np.ndarray, t0: float, ridge: float, gravity: float,
                      use_wls_irls: bool, conf_floor: float, time_tau: float,
                      irls_steps: int, huber_delta: float,
                      use_asym_curv: bool = False) -> tuple[np.ndarray, float, tuple[float, float]]:
    t = sub_pts[:, 0] - t0
    xy = sub_pts[:, 1:3]
    if use_asym_curv:
        t_neg = np.minimum(t, 0.0)
        t_pos = np.maximum(t, 0.0)
        design = np.column_stack([np.ones_like(t), t, t_pos, t_neg * t_neg, t_pos * t_pos])
        aug_rows = np.array([[0.0, 0.0, 0.0, ridge, 0.0],
                             [0.0, 0.0, 0.0, 0.0, ridge]], dtype=float)
        tgt_rows = np.array([[0.0, ridge * gravity],
                             [0.0, ridge * gravity]], dtype=float)
        if not use_wls_irls:
            ata = design.T @ design + aug_rows.T @ aug_rows
            atb = design.T @ xy + aug_rows.T @ tgt_rows
            try:
                fit = np.linalg.solve(ata, atb)
            except np.linalg.LinAlgError:
                fit = np.linalg.lstsq(np.vstack([design, aug_rows]), np.vstack([xy, tgt_rows]), rcond=None)[0]
        else:
            conf = sub_pts[:, 3]
            w_conf = np.clip((conf - conf_floor) / max(1.0 - conf_floor, 1e-6), 0.2, 1.0) ** 2
            w_time = np.exp(-0.5 * (t / max(time_tau, 1e-6)) ** 2)
            w0 = w_conf * w_time
            w = w0.copy()
            fit = None
            for _ in range(max(1, irls_steps)):
                sw = np.sqrt(w)[:, None]
                fit = np.linalg.lstsq(np.vstack([design * sw, aug_rows]), np.vstack([xy * sw, tgt_rows]), rcond=None)[0]
                res = design @ fit - xy
                r = np.hypot(res[:, 0], res[:, 1])
                w = w0 * np.minimum(1.0, huber_delta / np.maximum(r, 1e-6))
        error = float(np.sqrt(np.mean((design @ fit - xy) ** 2)))
        return fit, error, (float(fit[3, 1]), float(fit[4, 1]))

    design = np.column_stack([np.ones_like(t), t, np.maximum(t, 0.0), t * t])
    if not use_wls_irls:
        # NB26: Fast 4x4 normal equation solve (equivalent to augmented lstsq)
        ata = design.T @ design
        ata[3, 3] += ridge * ridge
        atb = design.T @ xy
        atb[3, 1] += (ridge * ridge) * gravity
        try:
            fit = np.linalg.solve(ata, atb)
        except np.linalg.LinAlgError:
            augmented = np.vstack([design, [0.0, 0.0, 0.0, ridge]])
            target = np.vstack([xy, [0.0, ridge * gravity]])
            fit = np.linalg.lstsq(augmented, target, rcond=None)[0]
        error = float(np.sqrt(np.mean((design @ fit - xy) ** 2)))
        return fit, error, (float(fit[3, 1]), float(fit[3, 1]))

    conf = sub_pts[:, 3]
    w_conf = np.clip((conf - conf_floor) / max(1.0 - conf_floor, 1e-6), 0.2, 1.0) ** 2
    w_time = np.exp(-0.5 * (t / max(time_tau, 1e-6)) ** 2)
    w0 = w_conf * w_time
    w = w0.copy()
    fit = None
    for _ in range(max(1, irls_steps)):
        sw = np.sqrt(w)[:, None]
        augmented = np.vstack([design * sw, [0.0, 0.0, 0.0, ridge]])
        target = np.vstack([xy * sw, [0.0, ridge * gravity]])
        fit = np.linalg.lstsq(augmented, target, rcond=None)[0]
        res = design @ fit - xy
        r = np.hypot(res[:, 0], res[:, 1])
        w = w0 * np.minimum(1.0, huber_delta / np.maximum(r, 1e-6))
    error = float(np.sqrt(np.mean((design @ fit - xy) ** 2)))
    return fit, error, (float(fit[3, 1]), float(fit[3, 1]))


def _fit_ballistic_window(nearby: np.ndarray, t0: float, ridge: float, gravity: float,
                          use_wls_irls: bool, conf_floor: float, time_tau: float,
                          irls_steps: int, huber_delta: float, use_loo: bool,
                          max_error: float, min_side_points: int,
                          min_total_points: int,
                          use_asym_curv: bool = False) -> tuple[np.ndarray, float, tuple[float, float]]:
    fit, error, curvs = _solve_window_fit(
        nearby, t0, ridge, gravity, use_wls_irls, conf_floor, time_tau,
        irls_steps, huber_delta, use_asym_curv=use_asym_curv,
    )
    if use_loo and error > max_error and len(nearby) >= min_total_points + 1:
        best_fit, best_err, best_curvs = fit, error, curvs
        for drop_idx in range(len(nearby)):
            sub = np.delete(nearby, drop_idx, axis=0)
            t_sub = sub[:, 0] - t0
            if (len(t_sub) < min_total_points
                    or np.count_nonzero(t_sub < 0) < min_side_points
                    or np.count_nonzero(t_sub > 0) < min_side_points):
                continue
            cand_fit, cand_err, cand_curvs = _solve_window_fit(
                sub, t0, ridge, gravity, use_wls_irls, conf_floor, time_tau,
                irls_steps, huber_delta, use_asym_curv=use_asym_curv,
            )
            if cand_err < best_err:
                best_fit, best_err, best_curvs = cand_fit, cand_err, cand_curvs
        if best_err <= max_error:
            return best_fit, best_err, best_curvs
    return fit, error, curvs


def _fit_dual_kink_bic(pts: np.ndarray, t0: float, single_err: float,
                       ridge: float, gravity: float, min_jump: float,
                       cfg: dict) -> tuple[np.ndarray, float] | None:
    """NB16: Joint dual-kink BIC fitting for fast tight-table counter-hit (bounce + hit)."""
    dual_win_left = float(cfg.get('dual_kink_left_win', 3.0))
    dual_win_right = float(cfg.get('dual_kink_right_win', 4.0))
    bic_min_gain = float(cfg.get('dual_kink_bic_min_gain', 4.0))
    dual_max_err = float(cfg.get('dual_kink_max_error', 4.5))
    max_vy_out = float(cfg.get('max_post_contact_vy', 25.0))

    sub = pts[(pts[:, 0] >= t0 - dual_win_left) & (pts[:, 0] <= t0 + dual_win_right)]
    n = len(sub)
    if n < 6:
        return None
    t = sub[:, 0] - t0
    if np.count_nonzero(t < 0) < 2 or np.count_nonzero(t > 0) < 3:
        return None
    xy = sub[:, 1:3]
    sse1 = (single_err * single_err) * n

    best = None
    for dt2 in (1.0, 1.5, 2.0, 2.5, 3.0):
        if np.count_nonzero((t > 0) & (t <= dt2)) < 1 or np.count_nonzero(t > dt2) < 1:
            continue
        design = np.column_stack([np.ones_like(t), t, np.maximum(t, 0.0), np.maximum(t - dt2, 0.0), t * t])
        ata = design.T @ design
        ata[4, 4] += ridge * ridge
        atb = design.T @ xy
        atb[4, 1] += (ridge * ridge) * gravity
        try:
            fit = np.linalg.solve(ata, atb)
        except np.linalg.LinAlgError:
            continue
        res = design @ fit - xy
        sse2 = float(np.sum(res * res))
        err2 = float(np.sqrt(sse2 / n))
        if err2 > dual_max_err:
            continue
        bic_gain = n * log((sse1 + 1e-6) / (sse2 + 1e-6)) - 2.0 * log(float(n))
        if bic_gain < bic_min_gain:
            continue
        vx, vy = fit[1]
        dx1, dy1 = fit[2]
        dx2, dy2 = fit[3]
        jump1 = -dy1
        if jump1 < min_jump or abs(dx1) > 0.55 * jump1:
            continue
        if not -0.8 <= fit[4, 1] <= 6.0 or vy < -8.0 or (vy + dy1) > max_vy_out:
            continue
        # Confirm second kink is an actual racket hit / sharp deflection
        if hypot(dx2, dy2) < 8.0:
            continue
        if best is None or err2 < best[1]:
            best = (fit, err2)
    return best


def _is_serve_toss_or_juggle(pts: np.ndarray, t0: float, vx: float, vy: float,
                             dx: float, dy: float) -> bool:
    """NB20: Reject vertical serve tosses and low-span pre-rally hand/paddle juggling."""
    sub = pts[np.abs(pts[:, 0] - t0) <= 4.0]
    if len(sub) < 4:
        return False
    x_span = float(np.ptp(sub[:, 1]))
    vx_out = vx + dx
    vy_out = vy + dy
    if abs(vx) < 4.5 and abs(vx_out) < 7.0 and vy_out < -22.0 and x_span < 55.0:
        return True
    if t0 < 35.0 and x_span < 35.0 and abs(vx) < 5.0 and abs(vx_out) < 5.0:
        return True
    return False


def _passes_geometry(x: float, y: float, t0_native: float, table_observations,
                     polygon, polygon_box, polygon_margin: float) -> bool:
    if not (np.isfinite([x, y]).all() and 0.0 <= x < 1920.0 and 0.0 <= y < 1080.0):
        return False
    box = local_box(table_observations, t0_native) if table_observations else None
    if box is not None and not (box[0] - 20.0 <= x <= box[2] + 20.0 and
                                box[1] - 20.0 <= y <= box[3] + 20.0):
        return False
    if polygon is not None:
        stable = box is None or polygon_box is None or np.max(np.abs(box - polygon_box)) <= 60.0
        if stable and cv2.pointPolygonTest(polygon, (float(x), float(y)), True) < -polygon_margin:
            return False
    return True


def _boundary_extrapolation_proposals(pts: np.ndarray, gravity: float, u_max: float,
                                      fps: float, timestamps, table_observations,
                                      polygon, polygon_box, polygon_margin: float,
                                      cfg: dict) -> list[tuple[float, float, float, float]]:
    """NB17: Recover clipped start-of-video or post-gap bounces by backward parabolic extrapolation."""
    min_vx = float(cfg.get('boundary_extrap_min_vx', 4.0))
    min_vy_up = float(cfg.get('boundary_extrap_min_vy_up', -6.0))
    max_err = float(cfg.get('boundary_extrap_max_err', 3.5))
    proposals: list[tuple[float, float, float, float]] = []

    seg_starts = [0]
    for i in range(1, len(pts)):
        if pts[i, 0] - pts[i - 1, 0] >= 4.0:
            seg_starts.append(i)

    for s_idx in seg_starts:
        first_u = float(pts[s_idx, 0])
        if s_idx == 0 and first_u > 6.0:
            continue
        sub = pts[s_idx:s_idx + 5]
        if len(sub) < 4 or sub[-1, 0] - sub[0, 0] > 6.0:
            continue
        t = sub[:, 0] - first_u
        xy = sub[:, 1:3]
        design = np.column_stack([np.ones_like(t), t, t * t])
        ata = design.T @ design
        ata[2, 2] += 16.0
        atb = design.T @ xy
        atb[2, 1] += 16.0 * gravity
        try:
            coef = np.linalg.solve(ata, atb)
        except np.linalg.LinAlgError:
            continue
        err = float(np.sqrt(np.mean((design @ coef - xy) ** 2)))
        if err > max_err:
            continue
        best = None
        for dt in np.arange(-2.0, 0.25, 0.25):
            u_cand = first_u + float(dt)
            if u_cand < 0.0 or u_cand >= u_max - 1.0:
                continue
            x = float(coef[0, 0] + coef[1, 0] * dt + coef[2, 0] * dt * dt)
            y = float(coef[0, 1] + coef[1, 1] * dt + coef[2, 1] * dt * dt)
            vx = float(coef[1, 0] + 2.0 * coef[2, 0] * dt)
            vy = float(coef[1, 1] + 2.0 * coef[2, 1] * dt)
            if vy > min_vy_up or abs(vx) < min_vx:
                continue
            t_nat = _equiv_to_native_t(u_cand, fps, timestamps)
            if not _passes_geometry(x, y, t_nat, table_observations, polygon, polygon_box, polygon_margin):
                continue
            score = float(abs(vy) / (1.0 + err))
            if best is None or score > best[0]:
                best = (score, u_cand, x, y)
        if best is not None:
            proposals.append(best)
    return proposals


def _batch_solve_standard_windows(
    pts: np.ndarray,
    t0_grid: np.ndarray,
    use_adaptive: bool,
    window: float,
    k_side_max: int,
    max_side_span: float,
    min_side_points: int,
    min_total_points: int,
    ridge: float,
    gravity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None]]:
    """NB26: Batched NumPy window selection + matrix normal-equation np.linalg.solve across all t0."""
    u = pts[:, 0]
    k_total = len(t0_grid)
    if k_total == 0 or len(u) == 0:
        empty_f = np.zeros((0, 4, 2), dtype=float)
        return np.zeros(0, dtype=int), empty_f, np.zeros(0, dtype=float), np.zeros(0, dtype=bool), []

    lo = np.searchsorted(u, t0_grid - window, side="left")
    hi = np.searchsorted(u, t0_grid + window, side="right")
    lt = np.searchsorted(u, t0_grid, side="left")
    gt = np.searchsorted(u, t0_grid, side="right")

    cnt_tot = hi - lo
    cnt_l = lt - lo
    cnt_r = hi - gt
    fixed_ok = (cnt_tot >= min_total_points) & (cnt_l >= min_side_points) & (cnt_r >= min_side_points)

    selected_indices: list[np.ndarray] = []
    valid_t_idx: list[int] = []
    lengths: list[int] = []
    fallback_pts_list: list[np.ndarray | None] = []

    if use_adaptive:
        l_lo = np.searchsorted(u, t0_grid - max_side_span, side="left")
        r_hi = np.searchsorted(u, t0_grid + max_side_span, side="right")
    else:
        l_lo = lo
        r_hi = hi

    for k in range(k_total):
        if fixed_ok[k]:
            idx = np.arange(lo[k], hi[k], dtype=int)
            valid_t_idx.append(k)
            selected_indices.append(idx)
            lengths.append(len(idx))
            fallback_pts_list.append(None)
        elif use_adaptive:
            left_start = max(int(l_lo[k]), int(lt[k]) - k_side_max)
            left_idx = np.arange(left_start, int(lt[k]), dtype=int)
            mid_idx = np.arange(int(lt[k]), int(gt[k]), dtype=int)
            right_end = min(int(r_hi[k]), int(gt[k]) + k_side_max)
            right_idx = np.arange(int(gt[k]), right_end, dtype=int)
            if (len(left_idx) >= min_side_points and len(right_idx) >= min_side_points
                    and (len(left_idx) + len(mid_idx) + len(right_idx)) >= min_total_points):
                idx = np.concatenate([left_idx, mid_idx, right_idx])
                valid_t_idx.append(k)
                selected_indices.append(idx)
                lengths.append(len(idx))
                fallback_pts_list.append(None)

    m_cnt = len(valid_t_idx)
    if m_cnt == 0:
        empty_f = np.zeros((0, 4, 2), dtype=float)
        return np.zeros(0, dtype=int), empty_f, np.zeros(0, dtype=float), np.zeros(0, dtype=bool), []

    p_max = max(lengths)
    t_mat = np.zeros((m_cnt, p_max), dtype=float)
    xy_mat = np.zeros((m_cnt, p_max, 2), dtype=float)
    mask = np.zeros((m_cnt, p_max), dtype=float)

    for m, (k, idx, plen) in enumerate(zip(valid_t_idx, selected_indices, lengths)):
        t_mat[m, :plen] = u[idx] - t0_grid[k]
        xy_mat[m, :plen] = pts[idx, 1:3]
        mask[m, :plen] = 1.0
        fallback_pts_list[m] = pts[idx]

    t_pos = np.maximum(t_mat, 0.0)
    t2 = t_mat * t_mat
    x_des = np.stack([mask, t_mat, t_pos, t2], axis=-1)  # (M, P, 4)

    ata = np.einsum("mpd,mpe->mde", x_des, x_des)
    ata[:, 3, 3] += ridge * ridge
    atb = np.einsum("mpd,mpc->mdc", x_des, xy_mat)
    atb[:, 3, 1] += (ridge * ridge) * gravity

    fits = np.zeros((m_cnt, 4, 2), dtype=float)
    singular_flags = np.zeros(m_cnt, dtype=bool)
    try:
        fits = np.linalg.solve(ata, atb)
    except np.linalg.LinAlgError:
        for m in range(m_cnt):
            try:
                fits[m] = np.linalg.solve(ata[m], atb[m])
            except np.linalg.LinAlgError:
                singular_flags[m] = True
                plen = lengths[m]
                aug = np.vstack([x_des[m, :plen], [0.0, 0.0, 0.0, ridge]])
                tgt = np.vstack([xy_mat[m, :plen], [0.0, ridge * gravity]])
                fits[m] = np.linalg.lstsq(aug, tgt, rcond=None)[0]

    preds = np.einsum("mpd,mdc->mpc", x_des, fits)
    sq_sum = np.sum(((preds - xy_mat) * mask[:, :, None]) ** 2, axis=(1, 2))
    counts_arr = np.asarray(lengths, dtype=float)
    errors = np.sqrt(sq_sum / (2.0 * np.maximum(1.0, counts_arr)))
    return np.asarray(valid_t_idx, dtype=int), fits, errors, counts_arr, fallback_pts_list


def infer_events(points, width, height, n_frames, table_observations=None,
                 polygon=None, polygon_box=None, config=None,
                 fps: float = 25.0, timestamps=None,
                 player_observations=None, patch_verifier=None,
                 frame_provider=None, audio_verifier=None,
                 audio_track=None, extra_proposals=None,
                 glare_mask=None,
                 return_details: bool = False):
    """Return finite, unique events; geometry and thresholds use a 1080p plane."""
    cfg = config or {}
    if int(n_frames) <= 0 or float(width) <= 0 or float(height) <= 0 or not points:
        return ([], []) if return_details else []
    if player_observations:
        cfg, _ = adapt_doubles_config(player_observations, cfg)
    window = float(cfg.get('fit_half_window', 2.5))
    use_adaptive = bool(cfg.get('use_adaptive_window', False))
    k_side_max = int(cfg.get('k_side_max', 3))
    max_side_span = float(cfg.get('max_side_span', 4.0))
    min_side_points = int(cfg.get('min_side_points', 2))
    min_total_points = int(cfg.get('min_total_points', 5))
    min_conf = float(cfg.get('min_point_confidence', 0.65))
    use_wls_irls = bool(cfg.get('use_wls_irls', False))
    conf_floor = float(cfg.get('conf_weight_floor', 0.45))
    time_tau = float(cfg.get('time_decay_tau', 3.0))
    irls_steps = int(cfg.get('irls_steps', 3))
    huber_delta = float(cfg.get('huber_delta', 4.0))
    use_loo = bool(cfg.get('use_loo_outlier', False))
    round_mode = str(cfg.get('frame_round_mode', 'ceil'))
    round_delta = float(cfg.get('frame_round_delta', 0.0))

    use_persp_grav = bool(cfg.get('use_perspective_gravity', False))
    use_table_scale = bool(cfg.get('use_table_scale_norm', False))
    use_phys_time = bool(cfg.get('use_physical_time', True))
    use_asym_curv = bool(cfg.get('use_asymmetric_curvature', False))
    use_dual_kink = bool(cfg.get('use_dual_kink_bic', False))
    use_boundary_extrap = bool(cfg.get('use_boundary_extrapolation', False))
    use_weak_rescue = bool(cfg.get('use_weak_impulse_rescue', False))
    weak_min_jump = float(cfg.get('weak_min_vertical_impulse', 6.0))
    weak_max_err = float(cfg.get('weak_max_fit_error', 2.5))
    weak_poly_margin = float(cfg.get('weak_polygon_margin', 5.0))
    use_serve_guard = bool(cfg.get('use_serve_toss_guard', False))
    use_dp_bridge = bool(cfg.get('use_dp_bridge', False))

    ridge = float(cfg.get('gravity_regularization', 4.0))
    min_jump = float(cfg.get('min_vertical_impulse', 15.0))
    max_error = float(cfg.get('max_fit_error', 6.0))
    polygon_margin = float(cfg.get('polygon_margin', 20.0))
    outlier_dev = float(cfg.get('outlier_max_deviation', 90.0))
    outlier_ratio = float(cfg.get('outlier_jump_ratio', 2.5))
    max_vy_out = float(cfg.get('max_post_contact_vy', 25.0))
    lat_max_vx = float(cfg.get('lateral_launch_max_vx', 5.0))
    lat_min_gain = float(cfg.get('lateral_launch_min_gain', 6.0))
    lat_dx_ratio = float(cfg.get('lateral_launch_dx_ratio', 0.30))

    use_inpaint = bool(cfg.get('use_short_gap_inpaint', False))
    inpaint_max_gap = int(cfg.get('inpaint_max_gap', 5))
    use_vec_fit = bool(cfg.get('use_vectorized_fit', True))
    use_rally_hmm = bool(cfg.get('use_rally_grammar_hmm', False))
    use_half_rescue = bool(cfg.get('use_grammar_half_rescue', False))
    use_invalid_sub = bool(cfg.get('use_invalid_subclassifier', False))

    use_glare = bool(cfg.get('use_glare_gate', False))
    min_glare_conf = float(cfg.get('min_glare_conf', 0.80))
    use_dead_chunk = bool(cfg.get('use_dead_ball_chunking', True))
    dead_gap_f = float(cfg.get('dead_ball_gap_frames', 20.0))
    align_mode = str(cfg.get('spatial_align_mode', 'contact'))

    filtered_pts = [
        BallPoint(p.frame_id, p.x * 1920 / width, p.y * 1080 / height, p.confidence)
        for p in sorted(points, key=lambda p: p.frame_id)
        if p.confidence >= min_conf and np.isfinite([p.x, p.y, p.confidence]).all()
    ]
    pts = np.asarray([(p.frame_id, p.x, p.y, p.confidence) for p in filtered_pts], dtype=float)
    if use_phys_time and len(pts) > 0:
        pts[:, 0] = _to_equiv_frames(pts[:, 0], fps, timestamps)
    pts = clean_trajectory_outliers(pts, outlier_dev, outlier_ratio)
    if use_glare and glare_mask is not None:
        pts = glare_gate_points(pts, glare_mask, min_glare_conf=min_glare_conf)
    if len(pts) < min_total_points:
        return ([], []) if return_details else []

    # NB41: For long multi-rally videos with dead-ball gaps > 20 frames, solve independently per chunk in O(N) RAM
    if use_dead_chunk and len(pts) >= min_total_points * 2:
        chunk_list = split_dead_ball_chunks(pts, max_gap_frames=dead_gap_f, min_chunk_len=min_total_points)
        if len(chunk_list) > 1:
            all_landings = []
            all_details = []
            for ch_pts in chunk_list:
                ch_bp = [
                    BallPoint(
                        int(round(_equiv_to_native_t(r[0], fps, timestamps) if use_phys_time else r[0])),
                        float(r[1] * width / 1920.0),
                        float(r[2] * height / 1080.0),
                        float(r[3]),
                    )
                    for r in ch_pts
                ]
                sub_cfg = dict(cfg, use_dead_ball_chunking=False)
                ev_c, det_c = infer_events(
                    ch_bp, width, height, n_frames, table_observations,
                    polygon, polygon_box, sub_cfg, fps=fps, timestamps=timestamps,
                    player_observations=player_observations, patch_verifier=patch_verifier,
                    frame_provider=frame_provider, audio_verifier=audio_verifier,
                    audio_track=audio_track, extra_proposals=extra_proposals,
                    glare_mask=glare_mask, return_details=True,
                )
                all_landings.extend(ev_c)
                all_details.extend(det_c)
            all_landings = sanitize_and_dedup_events(all_landings, width, height, n_frames)
            return (all_landings, all_details) if return_details else all_landings

    curvature = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        if abs((b[0] - a[0]) - 1.0) <= 0.15 and abs((c[0] - b[0]) - 1.0) <= 0.15:
            curvature.append(c[2] - 2.0 * b[2] + a[2])
    gravity = max(.5, float(np.median(curvature)) / 2.0) if curvature else 1.5

    if use_inpaint and len(pts) >= 4:
        # Clean native-frame BallPoints matching outlier-filtered timestamps, then inpaint <=5-frame gaps
        kept_native = [BallPoint(int(round(_equiv_to_native_t(r[0], fps, timestamps) if use_phys_time else r[0])),
                                 float(r[1]), float(r[2]), float(r[3])) for r in pts]
        inpaint_model = load_inpaint_model(cfg.get('inpaint_weights_path'))
        inpainted = physics_inpaint_short_gaps(
            kept_native, n_frames=n_frames, max_gap=inpaint_max_gap,
            gravity=gravity, min_conf=min_conf, model=inpaint_model,
        )
        pts = np.asarray([(p.frame_id, p.x, p.y, p.confidence) for p in inpainted], dtype=float)
        if use_phys_time and len(pts) > 0:
            pts[:, 0] = _to_equiv_frames(pts[:, 0], fps, timestamps)

    if use_persp_grav:
        g_alpha, g_beta, _ = fit_perspective_gravity(pts)
    else:
        g_alpha, g_beta = 0.0, gravity
    u_max = float(_to_equiv_frames(np.array([max(1, n_frames - 1)], dtype=float), fps, timestamps)[0]) if use_phys_time else float(n_frames - 1)

    use_player_ctx = bool(cfg.get('use_player_context', False))
    use_patch_ver = bool(cfg.get('use_patch_verifier', False))
    use_audio_ver = bool(cfg.get('use_audio_verifier', False))
    wrist_veto_th = float(cfg.get('wrist_repulsion_thresh', 0.85))
    torso_occl_veto = bool(cfg.get('torso_occlusion_veto', True))
    use_shadow_ch = bool(cfg.get('use_shadow_channel', True))
    patch_sz = int(cfg.get('patch_size', 128))
    patch_min_prob = float(cfg.get('patch_min_bounce_prob', 0.35))

    player_tracks = None
    player_profiles = None
    if use_player_ctx and player_observations:
        med_tbox = local_box(table_observations, 0) if table_observations else None
        tracker = ClosedSetPlayerTracker(max_players=int(cfg.get('max_players', 4)))
        player_tracks = tracker.track_sequence(
            player_observations,
            table_observations=table_observations,
            n_frames=n_frames,
            max_interp_gap=int(cfg.get('player_max_interp_gap', 6)),
        )
        player_profiles = infer_dominant_hands(player_tracks, points, table_box=med_tbox)

    raw = []
    cand_meta = {}
    u_lo = max(1.0, float(np.floor((pts[0, 0] - max(window, max_side_span)) * 4.0) / 4.0))
    u_hi = min(max(1.25, u_max), float(np.ceil((pts[-1, 0] + max(window, max_side_span)) * 4.0) / 4.0) + 0.25)
    t0_grid = np.arange(u_lo, max(u_lo + 0.25, u_hi), 0.25) if u_hi > u_lo else np.empty(0, dtype=float)

    def _eval_and_record(t0_val: float, fit: np.ndarray, error: float, q_pre: float, q_post: float, local_grav: float):
        t0_nat = _equiv_to_native_t(t0_val, fps, timestamps) if use_phys_time else t0_val
        box = local_box(table_observations, t0_nat) if table_observations else None

        eff_min_jump = min_jump
        if use_table_scale and box is not None:
            th = max(20.0, float(box[3] - box[1]))
            eff_min_jump = min_jump * float(np.clip(th / 180.0, 0.70, 1.20))

        vx, vy = float(fit[1, 0]), float(fit[1, 1])
        dx, dy = float(fit[2, 0]), float(fit[2, 1])
        jump = -dy

        if use_dual_kink and (error > max_error or (error > 2.5 and (jump < eff_min_jump or abs(dx) > 0.5 * jump))):
            dual_res = _fit_dual_kink_bic(pts, t0_val, error, ridge, local_grav, eff_min_jump, cfg)
            if dual_res is not None:
                fit_d, err_d = dual_res
                vx, vy = float(fit_d[1, 0]), float(fit_d[1, 1])
                dx, dy = float(fit_d[2, 0]), float(fit_d[2, 1])
                jump = -dy
                error = err_d
                q_pre = q_post = float(fit_d[4, 1])
                x, y = float(fit_d[0, 0]), float(fit_d[0, 1])
            elif error > max_error:
                return
            else:
                x, y = float(fit[0, 0]), float(fit[0, 1])
        else:
            x, y = float(fit[0, 0]), float(fit[0, 1])

        is_weak = False
        if jump < eff_min_jump:
            if use_weak_rescue and jump >= weak_min_jump and error <= weak_max_err:
                is_weak = True
            else:
                return
        if error > max_error or abs(dx) > .5 * jump:
            return
        spd = hypot(vx, vy)
        curv_hi = 8.0 if (use_asym_curv and spd > 60.0) else 6.0
        if not (-.8 <= q_pre <= curv_hi and -.8 <= q_post <= curv_hi) or vy < -8 or (vy + dy) > max_vy_out:
            return
        vx_out = vx + dx
        if vx * vx_out < 0 and min(abs(vx), abs(vx_out)) > 8:
            return
        if abs(vx) < lat_max_vx and (abs(vx_out) - abs(vx)) > lat_min_gain and abs(dx) > lat_dx_ratio * jump:
            return
        if use_serve_guard:
            if use_player_ctx and player_tracks is not None:
                if is_context_serve_toss(pts, player_tracks, player_profiles, t0_nat, x, y,
                                         vx, vy, dx, dy, table_box=box):
                    return
            elif _is_serve_toss_or_juggle(pts, t0_val, vx, vy, dx, dy):
                return
        if is_weak and not (vy > 1.5 and (vy + dy) < -1.5):
            return
        eff_poly_margin = weak_poly_margin if is_weak else polygon_margin
        if not _passes_geometry(x, y, t0_nat, table_observations, polygon, polygon_box, eff_poly_margin):
            return

        score = float(jump / (1 + error))
        ctx_feats = {}
        if use_player_ctx and player_tracks is not None:
            ctx_feats = extract_player_context_features(
                player_tracks, player_profiles, points, t0_nat, x, y,
                vx, vy, dx, dy, table_box=box,
            )
            if ctx_feats["wrist_repulsion_score"] >= wrist_veto_th and ctx_feats["ball_to_racket_dist_norm"] <= 0.35:
                return
            if torso_occl_veto and ctx_feats["occlusion_passage_flag"] > 0.5 and error > 3.5:
                return
            score = max(0.05, score - 0.5 * ctx_feats["wrist_repulsion_score"])

        cand_key = round(t0_val, 3)
        cand_meta[cand_key] = {
            "t0_equiv": t0_val,
            "t0_native": float(t0_nat),
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "dx": dx,
            "dy": dy,
            "jump": float(jump),
            "error": float(error),
            "q_pre": float(q_pre),
            "q_post": float(q_post),
            "score": float(score),
            "player_context": ctx_feats,
        }
        raw.append((score, t0_val, x, y))

    if use_vec_fit and not (use_wls_irls or use_asym_curv or use_persp_grav):
        valid_k, batch_fits, batch_errs, _, fb_pts = _batch_solve_standard_windows(
            pts, t0_grid, use_adaptive, window, k_side_max, max_side_span,
            min_side_points, min_total_points, ridge, gravity,
        )
        # Vectorized pre-filter: skip flat/invalid trajectories cleanly before Python loop
        jumps_b = -batch_fits[:, 2, 1]
        dxs_b = batch_fits[:, 2, 0]
        vys_b = batch_fits[:, 1, 1]
        curv_b = batch_fits[:, 3, 1]
        eff_floor_jump = weak_min_jump if use_weak_rescue else (min_jump * 0.65 if use_table_scale else min_jump)
        needs_loo = (batch_errs > max_error) if use_loo else np.zeros(len(valid_k), dtype=bool)
        needs_dual = ((batch_errs > max_error) | ((batch_errs > 2.5) & ((jumps_b < min_jump) | (np.abs(dxs_b) > 0.5 * jumps_b)))) if use_dual_kink else np.zeros(len(valid_k), dtype=bool)
        basic_pass = (
            (batch_errs <= max_error)
            & (jumps_b >= eff_floor_jump)
            & (np.abs(dxs_b) <= 0.5 * jumps_b)
            & (curv_b >= -0.8) & (curv_b <= 6.0)
            & (vys_b >= -8.0) & ((vys_b - jumps_b) <= max_vy_out)
        )
        inspect_mask = basic_pass | needs_loo | needs_dual
        for m in np.flatnonzero(inspect_mask):
            k = int(valid_k[m])
            t0_val = float(t0_grid[k])
            fit_m = batch_fits[m]
            err_m = float(batch_errs[m])
            q_val = float(fit_m[3, 1])
            if use_loo and err_m > max_error and fb_pts[m] is not None and len(fb_pts[m]) >= min_total_points + 1:
                fit_m, err_m, (q_val, _) = _fit_ballistic_window(
                    fb_pts[m], t0_val, ridge, gravity, False, conf_floor, time_tau,
                    irls_steps, huber_delta, True, max_error, min_side_points, min_total_points,
                    use_asym_curv=False,
                )
            _eval_and_record(t0_val, fit_m, err_m, q_val, q_val, gravity)
    else:
        for t0 in t0_grid:
            nearby = _select_window_points(
                pts, float(t0), use_adaptive, window, k_side_max, max_side_span,
                min_side_points, min_total_points,
            )
            t = nearby[:, 0] - t0
            if (len(t) < min_total_points
                    or np.count_nonzero(t < 0) < min_side_points
                    or np.count_nonzero(t > 0) < min_side_points):
                continue
            local_grav = float(np.clip(g_alpha * float(np.median(nearby[:, 2])) + g_beta, 0.4, 5.0)) if use_persp_grav else gravity
            fit, error, (q_pre, q_post) = _fit_ballistic_window(
                nearby, float(t0), ridge, local_grav, use_wls_irls, conf_floor, time_tau,
                irls_steps, huber_delta, use_loo, max_error, min_side_points, min_total_points,
                use_asym_curv=use_asym_curv,
            )
            _eval_and_record(float(t0), fit, error, q_pre, q_post, local_grav)

    if use_dp_bridge:
        for sc, tu, bx, by in detect_dp_bridge_proposals(pts, gravity, int(ceil(u_max)) + 1, cfg):
            t_nat = _equiv_to_native_t(tu, fps, timestamps) if use_phys_time else tu
            if _passes_geometry(bx, by, t_nat, table_observations, polygon, polygon_box, polygon_margin):
                raw.append((sc, tu, bx, by))

    if use_boundary_extrap:
        for sc, tu, bx, by in _boundary_extrapolation_proposals(
            pts, gravity, u_max, fps, timestamps, table_observations,
            polygon, polygon_box, polygon_margin, cfg,
        ):
            raw.append((sc, tu, bx, by))

    # Optional NB09+NB19 Visual Patch Verification & sub-frame/sub-pixel offset refinement
    if use_patch_ver and patch_verifier is not None and getattr(patch_verifier, "available", False) and frame_provider is not None and raw:
        stacks = []
        phys_vecs = []
        shadow_scores = []
        valid_raw = []
        for sc, tu, bx, by in raw:
            t_nat = _equiv_to_native_t(tu, fps, timestamps) if use_phys_time else tu
            cf = int(round(t_nat))
            frames_5 = [frame_provider(int(np.clip(cf + off, 0, max(0, n_frames - 1)))) for off in (-2, -1, 0, 1, 2)]
            if any(fr is None for fr in frames_5):
                continue
            box_loc = local_box(table_observations, t_nat) if table_observations else polygon_box
            st, ssum = extract_contact_patch_stack(
                frames_5, (bx, by), polygon=polygon, table_box=box_loc,
                frame_wh=(1920, 1080), patch_size=patch_sz, use_shadow_channel=use_shadow_ch,
            )
            meta = cand_meta.get(round(float(tu), 3), {})
            pctx = meta.get("player_context", {})
            pvec = np.asarray([
                meta.get("vx", 0.0) / 30.0,
                meta.get("vy", 0.0) / 30.0,
                meta.get("dx", 0.0) / 30.0,
                meta.get("dy", -15.0) / 30.0,
                meta.get("jump", 15.0) / 40.0,
                meta.get("error", 2.0) / 6.0,
                meta.get("q_pre", 1.5) / 5.0,
                meta.get("q_post", 1.5) / 5.0,
                ssum["shadow_contact_score_t0"],
                ssum["shadow_convergence_ratio"] / 4.0,
                ssum["table_mask_coverage"],
                pctx.get("wrist_repulsion_score", 0.0),
                pctx.get("min_wrist_norm_dist", 2.0) / 3.0,
                pctx.get("ball_to_racket_dist_norm", 2.0) / 3.0,
                pctx.get("min_torso_norm_dist", 2.0) / 3.0,
                pctx.get("is_racket_hit_prob", 0.0),
            ], dtype=np.float32)
            stacks.append(st)
            phys_vecs.append(pvec)
            shadow_scores.append(ssum["shadow_contact_score_t0"])
            valid_raw.append((sc, tu, bx, by, t_nat))
        if stacks:
            preds = patch_verifier.predict_batch(np.stack(stacks, axis=0), np.stack(phys_vecs, axis=0), shadow_scores)
            updated_raw = []
            for (sc, tu, bx, by, _), pred in zip(valid_raw, preds):
                key = round(float(tu), 3)
                if key in cand_meta:
                    cand_meta[key]["patch"] = {
                        "bounce_prob": pred.bounce_prob,
                        "predicted_class": pred.predicted_class,
                        "shadow_score": pred.shadow_score,
                        "dt": pred.dt,
                        "dx": pred.dx,
                        "dy": pred.dy,
                    }
                if pred.bounce_prob < patch_min_prob:
                    continue
                updated_raw.append((sc * (0.4 + 0.8 * pred.bounce_prob), tu, bx, by))
            raw = updated_raw

    # Optional NB24 Acoustic Dual-Modal Verification with automatic desync mute gate
    if use_audio_ver and audio_track is not None and raw:
        if audio_verifier is None:
            audio_verifier = AudioVerifier(
                max_offset_ms=float(cfg.get('audio_max_offset_ms', 50.0)),
                match_window_ms=float(cfg.get('audio_match_window_ms', 20.0)),
            )
        vis_secs = [
            (_equiv_to_native_t(tu, fps, timestamps) if use_phys_time else tu) / max(1.0, float(fps))
            for _, tu, _, _ in raw
        ]
        sync_rep, a_scores = audio_verifier.verify_candidates(vis_secs, audio_track)
        if not sync_rep.is_muted:
            rescored = []
            for (sc, tu, bx, by), asc in zip(raw, a_scores):
                key = round(float(tu), 3)
                if key in cand_meta:
                    cand_meta[key]["audio"] = {
                        "muted": False,
                        "peak_onset_z": asc.peak_onset_z,
                        "bounce_prob": asc.acoustic_bounce_prob,
                        "score_delta": asc.score_delta,
                    }
                rescored.append((max(0.05, sc + asc.score_delta), tu, bx, by))
            raw = rescored

    # NB31: Optional WBF-1D fusion when multi-branch proposals or use_wbf_1d are enabled
    if bool(cfg.get('use_wbf_1d', False)) and (raw or extra_proposals):
        wbf_props = [EventProposal(t=float(tu), x=float(bx), y=float(by), prob=min(1.0, float(sc) / 20.0), source="physics", weight=1.0)
                     for sc, tu, bx, by in raw]
        if extra_proposals:
            wbf_props.extend(extra_proposals)
        fused = wbf_1d_events(
            wbf_props,
            max_dt=float(cfg.get('wbf_max_dt', 1.5)),
            max_dist_px=float(cfg.get('wbf_max_dist_px', 35.0)),
        )
        raw = [(float(fe.score * 20.0), fe.t, fe.x, fe.y) for fe in fused]

    chosen = []
    for proposal in sorted(raw, key=lambda p: -p[0]):
        if any(abs(proposal[1] - old[1]) < 3 for old in chosen):
            continue
        chosen.append(proposal)
    chosen.sort(key=lambda p: p[1])

    # NB32/NB33/NB34: Optional soft rally grammar HMM, missing-half rescue, and invalid sub-classifier
    if (use_rally_hmm or use_invalid_sub or use_half_rescue) and chosen:
        g_cands = []
        for idx_c, (score, tu, x, y) in enumerate(chosen):
            t_nat = _equiv_to_native_t(tu, fps, timestamps) if use_phys_time else tu
            meta = cand_meta.get(round(float(tu), 3), {})
            g_cands.append(GrammarCandidate(
                index=idx_c,
                score=float(score),
                t0_equiv=float(tu),
                t0_native=float(t_nat),
                x=float(x),
                y=float(y),
                vx=float(meta.get("vx", 0.0)),
                vy=float(meta.get("vy", 0.0)),
                dx=float(meta.get("dx", 0.0)),
                dy=float(meta.get("dy", -score)),
                jump=float(meta.get("jump", 15.0)),
                error=float(meta.get("error", 2.0)),
                poly_signed_dist=_signed_poly_dist(polygon, float(x), float(y)),
            ))
        if use_rally_hmm or use_invalid_sub:
            kept_g, hmm_dec = decode_rally_grammar(
                g_cands, pts, table_observations, polygon, polygon_box, cfg, local_box_fn=local_box,
            )
            for dec in hmm_dec:
                kmeta = round(dec["t0_equiv"], 3)
                if kmeta in cand_meta:
                    cand_meta[kmeta]["grammar"] = dec
        else:
            kept_g = g_cands

        if use_half_rescue and len(kept_g) >= 2:
            kept_g = grammar_missing_half_rescue(
                kept_g, pts, table_observations, polygon, polygon_box, gravity, fps, timestamps,
                cfg, local_box_fn=local_box, solve_window_fn=_solve_window_fit,
                equiv_to_native_fn=_equiv_to_native_t, passes_geom_fn=_passes_geometry,
            )
        chosen = [(gc.score, gc.t0_equiv, gc.x, gc.y) for gc in kept_g]

    landings = []
    scores = []
    chosen_details = []
    for score, tu, x, y in chosen:
        t_nat = _equiv_to_native_t(tu, fps, timestamps) if use_phys_time else tu
        fid = _quantize_frame(t_nat, round_mode, round_delta)
        if 0 <= fid < n_frames:
            key = round(float(tu), 3)
            meta = cand_meta.get(key, {})
            ax, ay = apply_contact_spatial_alignment(
                float(x), float(y),
                float(meta.get("vx", 0.0)), float(meta.get("vy", 0.0)),
                float(meta.get("dx", 0.0)), float(meta.get("dy", 0.0)),
                float(t_nat), int(fid), mode=align_mode,
            )
            landings.append(Landing(fid, ax * width / 1920, ay * height / 1080))
            scores.append(score)
            chosen_details.append(cand_meta.get(key, {"t0_equiv": float(tu), "t0_native": float(t_nat), "x": float(ax), "y": float(ay), "score": float(score)}))
    clean = sanitize_and_dedup_events(landings, width, height, n_frames, scores=scores)
    if return_details:
        return clean, chosen_details
    return clean
