"""Benchmark two single-view ball fits against TT3D (requires NumPy).
Usage: python evaluate.py <tt3d/data/evaluation> --output-dir .
"""
import argparse
import ast
import csv
from pathlib import Path

import numpy as np


def read_camera(path):
    config = {}
    for line in path.read_text().splitlines():
        if line.strip():
            key, value = line.split(":", 1)
            config[key] = ast.literal_eval(value.strip())
    rotvec = np.array(config["rvec"])
    angle = np.linalg.norm(rotvec)
    x, y, z = rotvec / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    return rotation, np.array(config["tvec"]), config["f"], np.array([config["w"], config["h"]]) / 2


def project(xyz, camera):
    rot, trans, focal, center = camera
    camera_points = xyz @ rot.T + trans
    return focal * camera_points[:, :2] / camera_points[:, 2:3] + center, camera_points[:, 2]


def tabletop_intersection(uv, camera):
    rot, trans, focal, center = camera
    rays = np.column_stack([(uv - center) / focal, np.ones(len(uv))]) @ rot
    origin = -rot.T @ trans
    return origin + rays * ((0.020 - origin[2]) / rays[:, 2:3])


def fit_flight(times, uv, camera):
    """Estimate one unknown bounce and the incoming and outgoing velocities."""
    if len(times) < 6:
        return None
    rot, trans, focal, center = camera
    normalized = (uv - center) / focal
    # Eliminating depth yields two linear pinhole equations per observation.
    direction = rot[:2] - normalized[:, :, None] * rot[2]
    offset = trans[:2] - normalized * trans[2]
    best = None
    for bounce_time in np.arange(times[2] + 0.001, times[-3], 0.002):
        dt = times - bounce_time
        before = dt < 0
        z_offset = 0.020 - 0.5 * 9.81 * dt**2
        design = np.concatenate([direction[:, :, :2],
                                 direction * (dt * before)[:, None, None],
                                 direction * (dt * ~before)[:, None, None]], axis=2)
        target = -offset - direction[:, :, 2] * z_offset[:, None]
        params, _, rank, _ = np.linalg.lstsq(design.reshape(-1, 8), target.ravel(), rcond=None)
        bx, by = params[:2]
        if rank < 8 or abs(bx) > 0.7625 or abs(by) > 1.37:
            continue
        if params[4] >= 0 or params[7] <= 0:
            continue
        velocity = np.where(before[:, None], params[2:5], params[5:])
        predicted = np.array([bx, by, 0]) + dt[:, None] * velocity
        predicted[:, 2] += z_offset
        pixels, depth = project(predicted, camera)
        if np.min(depth) <= 0:
            continue
        rmse = np.sqrt(np.mean(np.sum((pixels - uv)**2, axis=1)))
        if best is None or rmse < best[0]:
            best = (rmse, bounce_time, predicted, np.array([bx, by]))
    return best


def fit_image_contact(times, uv, camera):
    """Localize bounce by a continuous piecewise quadratic in the image, then lift."""
    if len(times) < 6:
        return None
    best = None
    for bounce_time in np.arange(times[2] + 0.001, times[-3], 0.002):
        dt = times - bounce_time
        pre, post = np.minimum(dt, 0), np.maximum(dt, 0)
        design = np.column_stack([np.ones(len(dt)), pre, pre**2, post, post**2])
        coeffs = np.linalg.lstsq(design, uv, rcond=None)[0]
        residual = np.sum((design @ coeffs - uv)**2)
        if best is None or residual < best[0]:
            best = residual, bounce_time, coeffs[0]
    if best is None:
        return None
    _, bounce_time, uv_bounce = best
    contact = tabletop_intersection(uv_bounce[None, :], camera)[0]
    if abs(contact[0]) > 0.7625 or abs(contact[1]) > 1.37:
        return None
    rot, trans, focal, center = camera
    normalized = (uv - center) / focal
    direction = rot[:2] - normalized[:, :, None] * rot[2]
    dt = times - bounce_time
    # Linear drag is an approximation of the authors' quadratic force.
    # One shared incoming vertical velocity with a coefficient of restitution
    # from TT3D. Horizontal velocities can change at contact (table friction).
    restitution = 0.85
    nominal_speed = 8.0
    damping = 3.8e-4 / 2.7e-3 * nominal_speed
    travel = -np.expm1(-damping * dt) / damping
    grav_displacement = -9.81 * (dt - travel) / damping
    before = dt < 0
    vertical_factor = np.where(before, 1.0, -restitution)
    design = np.concatenate([direction[:, :, :2] * (travel * before)[:, None, None],
                             direction[:, :, :2] * (travel * ~before)[:, None, None],
                             direction[:, :, 2:] * (travel * vertical_factor)[:, None, None]], axis=2)
    target = -(direction @ contact + trans[:2] - normalized * trans[2]
               + direction[:, :, 2] * grav_displacement[:, None])
    v, _, rank, _ = np.linalg.lstsq(design.reshape(-1, 5), target.ravel(), rcond=None)
    if rank < 5 or v[4] >= 0:
        return None
    horizontal = np.where(before[:, None], v[:2], v[2:4])
    velocity = np.column_stack([horizontal, v[4] * vertical_factor])
    predicted = contact + travel[:, None] * velocity
    predicted[:, 2] += grav_displacement
    pixels, depth = project(predicted, camera)
    if np.min(depth) <= 0:
        return None
    return np.sqrt(np.mean(np.sum((pixels - uv)**2, axis=1))), bounce_time, predicted, contact[:2]



def reference_contact(path):
    """Use the unique near-table local minimum in the measured 200 Hz stream."""
    reference = np.loadtxt(path, delimiter=",", skiprows=1)
    t = reference[:, 0] - reference[0, 0]
    z = reference[:, 3]
    candidates = []
    for i in range(1, len(t) - 1):
        x, y = reference[i, 1:3]
        if not (0.025 < t[i] < t[-1] - 0.025 and abs(x) <= 0.7625 and abs(y) <= 1.37):
            continue
        if not (-0.04 <= z[i] <= 0.08 and z[i] == z[np.abs(t - t[i]) <= 0.025].min()):
            continue
        shoulder_height = np.interp([t[i] - 0.025, t[i] + 0.025], t, z).min()
        if shoulder_height - z[i] >= 0.015:
            candidates.append(i)
    if len(candidates) == 1:
        i = candidates[0]
        return t[i], reference[i, 1:3]
    return None

def evaluate(dataset, method):
    records = []
    for view in ["side", "oblique", "back"]:
        camera = read_camera(dataset / (view + ".yaml"))
        for condition, suffix in [("clean", "_no_noise"), ("noisy", "")]:
            files = sorted((dataset / (view + suffix)).glob("*.csv"))
            if not files:
                raise FileNotFoundError(dataset / (view + suffix))
            for path in files:
                # Strict separation: only time, u and v are read before the fit.
                obs = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 4, 5), ndmin=2)
                t, uv = obs[:, 0], obs[:, 1:3]
                flat = tabletop_intersection(uv, camera)
                fit = method(t, uv, camera)
                gt = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2, 3), ndmin=2)
                alignment_error = np.sqrt(np.mean(np.sum((project(gt, camera)[0] - uv)**2, axis=1)))
                if condition == "clean" and alignment_error > 1e-5:
                    raise RuntimeError(f"Projection convention mismatch in {path}: {alignment_error} px")
                entry = dict(method=method.__name__, view=view, condition=condition, trajectory_id=path.stem, frames=len(t),
                             status="ok" if fit else "no_candidate",
                             flat_mean_cm=100*np.linalg.norm(flat-gt, axis=1).mean(),
                             mean_3d_cm=None, mean_vertical_cm=None,
                             reproj_rmse_px=None, bounce_time_sec=None,
                             bounce_xy_error_cm=None, bounce_time_error_ms=None)
                if fit is not None:
                    rmse, bounce, pred, contact_xy = fit
                    contact_ref = reference_contact(dataset / '3D_gt' / path.name)
                    if contact_ref is not None:
                        ref_time, ref_xy = contact_ref
                        entry.update(bounce_xy_error_cm=100*np.linalg.norm(contact_xy - ref_xy),
                                     bounce_time_error_ms=1000*abs(bounce - ref_time))
                    entry.update(mean_3d_cm=100*np.linalg.norm(pred-gt, axis=1).mean(),
                                 mean_vertical_cm=100*np.abs(pred[:, 2]-gt[:, 2]).mean(),
                                 reproj_rmse_px=rmse, bounce_time_sec=bounce)
                records.append(entry)
    return records


def summarize(records):
    for method, view, condition in sorted({(r["method"], r["view"], r["condition"]) for r in records}):
        trials = [r for r in records if (r["method"], r["view"], r["condition"]) == (method, view, condition)]
        fits = [r for r in trials if r["status"] == "ok"]
        errors = np.array([r["mean_3d_cm"] for r in fits])
        contacts = [r for r in fits if r['bounce_xy_error_cm'] is not None]
        yield dict(method=method, view=view, condition=condition, total=len(trials), fits=len(fits),
                   coverage_pct=100*len(fits)/len(trials), mean_3d_cm=np.mean(errors),
                   median_3d_cm=np.median(errors),
                   evaluated_contacts=len(contacts),
                   median_bounce_xy_cm=np.median([r['bounce_xy_error_cm'] for r in contacts]),
                   p90_bounce_xy_cm=np.percentile([r['bounce_xy_error_cm'] for r in contacts], 90),
                   median_bounce_time_ms=np.median([r['bounce_time_error_ms'] for r in contacts]), p90_3d_cm=np.percentile(errors, 90),
                   within_20cm_pct_all=100*np.sum(errors <= 20)/len(trials),
                   flat_mean_cm_same_fits=np.mean([r["flat_mean_cm"] for r in fits]),
                   mean_reprojection_rmse_px=np.mean([r["reproj_rmse_px"] for r in fits]))


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    records = evaluate(args.dataset, fit_flight) + evaluate(args.dataset, fit_image_contact)
    write_csv(args.output_dir / "trajectories.csv", records)
    write_csv(args.output_dir / "summary.csv", list(summarize(records)))
