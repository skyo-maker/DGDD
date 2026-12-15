"""Liuchenyi's adaptive, batched contact fits. Times are in 25 FPS units."""
from __future__ import annotations

import numpy as np


def _design(t):
    return np.stack([np.ones_like(t), t, np.maximum(t, 0), t*t], axis=-1)


def _scalar_fit(points, t0, ridge, gravity):
    """Stable reference solver for singular windows and leave-one-out refits."""
    design = _design(points[:, 0] - t0)
    xy = points[:, 1:3]
    fit = np.linalg.lstsq(np.vstack([design, [0, 0, 0, ridge]]),
                          np.vstack([xy, [0, ridge * gravity]]), rcond=None)[0]
    return fit, float(np.sqrt(np.mean((design @ fit - xy) ** 2)))


def _batch(points, grid, cfg, gravity):
    times = points[:, 0]
    window = cfg['fit_half_window']
    lo = times.searchsorted(grid - window)
    hi = times.searchsorted(grid + window, side='right')
    left = times.searchsorted(grid)
    right = times.searchsorted(grid, side='right')
    # Start with the dense window. Only expand a side when support is missing;
    # then take at most the two closest points per side, plus the center.
    sparse = (hi-lo < 5) | (left-lo < 2) | (hi-right < 2)
    span = cfg['max_side_span']
    lo[sparse] = np.maximum(times.searchsorted(grid[sparse]-span), left[sparse]-2)
    hi[sparse] = np.minimum(times.searchsorted(grid[sparse]+span, side='right'), right[sparse]+2)
    ok = (hi-lo >= 5) & (left-lo >= 2) & (hi-right >= 2)
    grid, lo, hi = grid[ok], lo[ok], hi[ok]
    if not len(grid):
        return

    idx = lo[:, None] + np.arange(max(hi-lo))
    mask = (idx < hi[:, None])[..., None]
    samples = points[np.minimum(idx, len(points)-1)]
    design = _design(samples[:, :, 0] - grid[:, None]) * mask
    xy = samples[:, :, 1:3] * mask
    ridge = cfg['gravity_regularization']
    gram = np.einsum('mpd,mpe->mde', design, design)
    gram[:, 3, 3] += ridge**2
    rhs = np.einsum('mpd,mpc->mdc', design, xy)
    rhs[:, 3, 1] += ridge**2 * gravity
    try:
        fits = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        fits = np.stack([_scalar_fit(points[a:b], t, ridge, gravity)[0]
                         for a, b, t in zip(lo, hi, grid)])
    residual = np.einsum('mpd,mdc->mpc', design, fits) - xy
    errors = np.sqrt((residual**2).sum(axis=(1, 2)) / (2*(hi-lo)))
    for a, b, t0, fit, error in zip(lo, hi, grid, fits, errors):
        if error > cfg['max_fit_error'] and b-a >= 6:
            # A removed point must never be the only evidence for one side.
            for i in range(b-a):
                sub = np.delete(points[a:b], i, axis=0)
                if (sub[:, 0] < t0).sum() < 2 or (sub[:, 0] > t0).sum() < 2:
                    continue
                alt, err = _scalar_fit(sub, t0, ridge, gravity)
                if err < error:
                    fit, error = alt, err
        if error <= cfg['max_fit_error']:
            yield t0, fit, error


def fitted_contacts(points, end_time, cfg):
    """Yield admissible single-impulse fits, with bounded temporary arrays."""
    dt = np.diff(points[:, 0])
    consecutive = (np.abs(dt - 1) <= .15)
    curvature = np.diff(points[:, 2], n=2)[consecutive[1:] & consecutive[:-1]]
    gravity = max(.5, float(np.median(curvature)) / 2) if len(curvature) else 1.5
    start = max(1., np.floor(points[0, 0]*4)/4)
    stop = min(end_time, points[-1, 0])
    for t in np.arange(start, stop, 128.):
        for t0, fit, error in _batch(points, np.arange(t, min(t+128., stop), .25), cfg, gravity):
            vx, vy = fit[1]
            dx, dy = fit[2]
            jump = -dy
            if jump < cfg['min_vertical_impulse'] or abs(dx) > .5 * jump:
                continue
            if not -.8 <= fit[3, 1] <= 6 or vy < -8 or vy+dy > cfg['max_post_contact_vy']:
                continue
            if vx*(vx+dx) < 0 and min(abs(vx), abs(vx+dx)) > 8:
                continue
            if abs(vx) < 5 and abs(vx+dx)-abs(vx) > 6 and abs(dx) > .30*jump:
                continue
            yield t0, fit[0], jump / (1+error)
