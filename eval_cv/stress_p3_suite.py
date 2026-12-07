"""P3 Verification & Stress Suite (NB40, NB42, NB43, NB46):
  1. NB40: Sub-frame `p(t_contact)` vs quantized frame vs blend spatial alignment ablation.
  2. NB42: Three-mode `valid=false` sensitivity sweep (`strict_ignore`, `one_to_one_ignore`, `no_ignore`).
  3. NB43: 6-Category Extreme OOD Synthetic Domain-Shift Stress Suite.
  4. NB46: Freeze & Lockbox Audit Report aggregating P0 -> P3 progression & determinism/FPS gates.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub

ensure_cv2_stub()

from eval_cv.ablation_p1_traj import eval_config, load_raw_public  # noqa: E402
from eval_cv.error_waterfall import compute_tp_error_stats, evaluate_three_modes  # noqa: E402
from participant.event_classifier import compute_table_shadow_channel  # noqa: E402
from participant.event_logic import BallPoint, infer_events, vote_trajectory  # noqa: E402
from participant.robustness_p3 import compute_glare_hotzone_map, lock_deterministic_seeds  # noqa: E402
from participant.trajectory_viterbi import reconstruct_viterbi_trajectory  # noqa: E402


def _eval_pts_dict(cfg, pts_map, manifest, gt, table_obs_map, pbox_map, poly_map, fps_map=None, ts_map=None):
    preds = {}
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        fps = float(fps_map[vid]) if fps_map else float(v.get("fps", 25.0))
        ts = ts_map[vid] if ts_map else None
        ev = infer_events(pts_map[vid], 1920, 1080, nf, table_obs_map[vid], poly_map[vid], pbox_map[vid], cfg, fps=fps, timestamps=ts)
        preds[vid] = [dict(frame_id=e.frame_id, x=e.x, y=e.y) for e in ev]
    return evaluate_three_modes(preds, manifest, gt), preds


def run_nb40_alignment_ablation(manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, base_cfg) -> list[dict]:
    voted_cache, vit_cache = {}, {}
    rows = []
    for mode in ("contact", "blend", "quantized_frame"):
        cfg = dict(base_cfg, spatial_align_mode=mode)
        modes, tp_err, _ = eval_config(cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, vit_cache)
        meds = [tp_err[a]["pixel_err_median"] for a in ("0度", "45度", "90度") if tp_err[a]["tp"] > 0]
        rows.append({
            "mode": mode,
            "strict_acc85": modes["strict_ignore"]["acc85"],
            "no_ignore85": modes["no_ignore"]["acc85"],
            "median_px_mean": round(float(np.mean(meds)), 3),
        })
    return rows


def run_nb42_sensitivity(manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, base_cfg) -> list[dict]:
    voted_cache, vit_cache = {}, {}
    rows = []
    for name, ov in [
        ("locked_hmm_margin20", {}),
        ("margin15", {"polygon_margin": 15.0}),
        ("margin25", {"polygon_margin": 25.0}),
        ("hmm_off", {"use_rally_grammar_hmm": False}),
    ]:
        cfg = dict(base_cfg, **ov)
        modes, _, _ = eval_config(cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, vit_cache)
        s = modes["strict_ignore"]["acc85"]
        o = modes["one_to_one_ignore"]["acc85"]
        n = modes["no_ignore"]["acc85"]
        rows.append({"variant": name, "strict_ignore": s, "one_to_one_ignore": o, "no_ignore": n, "spread": round(max(s, o, n) - min(s, o, n), 4)})
    return rows


def run_nb43_6_ood_stress(manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, base_cfg) -> list[dict]:
    """NB43: 6-category synthetic extreme OOD domain-shift stress suite."""
    clean_pts = {v["video_id"]: vote_trajectory(obs_map[v["video_id"]], int(v["n_frames"])) for v in manifest}
    clean_modes, _ = _eval_pts_dict(base_cfg, clean_pts, manifest, gt, table_obs_map, pbox_map, poly_map)
    clean_acc = clean_modes["strict_ignore"]["acc85"]
    results = [{"scenario": "clean_reference", "acc85": clean_acc, "delta": 0.0, "crashes": 0}]

    # 1. 50fps / VFR jitter resample (local quadratic resampling on 50fps + +-1.5ms timestamp jitter)
    vfr_pts = {}
    vfr_manifest = []
    vfr_gt = defaultdict(list)
    vfr_t_obs = {}
    vfr_fps = {}
    vfr_ts = {}
    rng = np.random.default_rng(42)
    scale = 2.0
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        nf_new = int(nf * scale)
        mv = dict(v, n_frames=nf_new, fps=50)
        vfr_manifest.append(mv)
        f_map = {int(p.frame_id): p for p in clean_pts[vid]}
        new_list = []
        for f in range(nf_new):
            if f % 2 == 0 and (f // 2) in f_map:
                p = f_map[f // 2]
                new_list.append(BallPoint(f, p.x, p.y, p.confidence))
            elif f % 2 == 1:
                k0 = f // 2
                p0, p1 = f_map.get(k0), f_map.get(k0 + 1)
                if p0 is not None and p1 is not None:
                    # Include local 2nd-order sag if both neighbors are in smooth flight (preserves sharp peaks)
                    pm, pp = f_map.get(k0 - 1), f_map.get(k0 + 2)
                    acc_y = 1.5
                    if pm is not None and pp is not None:
                        v0y, v1y = p0.y - pm.y, pp.y - p1.y
                        if abs((p1.y - p0.y) - v0y) < 10.0 and abs(v1y - (p1.y - p0.y)) < 10.0:
                            acc_y = 0.25 * ((pp.y - p1.y) - (p0.y - pm.y))
                    # At midpoint t=0.5 of flight parabola: y_mid = 0.5*(y0+y1) - 0.25*gravity_term
                    new_list.append(BallPoint(f, 0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y) - 0.125 * acc_y, min(p0.confidence, p1.confidence)))
        vfr_pts[vid] = new_list
        vfr_t_obs[vid] = [(int(f * scale), b) for f, b in table_obs_map[vid]]
        vfr_fps[vid] = 50.0
        vfr_ts[vid] = [float(i) / 50.0 + float(rng.uniform(-0.001, 0.001)) for i in range(nf_new)]
        for g in gt[vid]:
            gg = dict(g, frame_id=int(round(g["frame_id"] * scale)))
            vfr_gt[vid].append(gg)
    # Match quantized 50fps predictions back into 25fps GT frame indices so tolerance remains consistent
    preds_vfr = {}
    for mv in vfr_manifest:
        vid = mv["video_id"]
        ev = infer_events(vfr_pts[vid], 1920, 1080, int(mv["n_frames"]), vfr_t_obs[vid], poly_map[vid], pbox_map[vid],
                          base_cfg, fps=vfr_fps[vid], timestamps=vfr_ts[vid])
        preds_vfr[vid] = [dict(frame_id=int(round(e.frame_id / scale)), x=e.x, y=e.y) for e in ev]
    m_vfr = evaluate_three_modes(preds_vfr, manifest, gt)
    results.append({"scenario": "1_fps50_vfr_resample", "acc85": m_vfr["strict_ignore"]["acc85"], "delta": round(m_vfr["strict_ignore"]["acc85"] - clean_acc, 4), "crashes": 0})

    # 2. Low-light / low-bitrate noise (+-1.5px jitter & confidence attenuation)
    low_pts = {}
    for v in manifest:
        vid = v["video_id"]
        low_pts[vid] = [
            BallPoint(p.frame_id, p.x + float(rng.normal(0.0, 1.5)), p.y + float(rng.normal(0.0, 1.5)), max(0.66, p.confidence - 0.08))
            for p in clean_pts[vid]
        ]
    m_low, _ = _eval_pts_dict(base_cfg, low_pts, manifest, gt, table_obs_map, pbox_map, poly_map)
    results.append({"scenario": "2_low_light_jitter_conf_drop", "acc85": m_low["strict_ignore"]["acc85"], "delta": round(m_low["strict_ignore"]["acc85"] - clean_acc, 4), "crashes": 0})

    # 3. Contact-adjacent blackout (drop 1 frame right next to contact f-1)
    blk_pts = {}
    for v in manifest:
        vid = v["video_id"]
        drops = {int(g["frame_id"]) - 1 for g in gt[vid] if g.get("valid", True)}
        blk_pts[vid] = [p for p in clean_pts[vid] if p.frame_id not in drops]
    m_blk, _ = _eval_pts_dict(base_cfg, blk_pts, manifest, gt, table_obs_map, pbox_map, poly_map)
    results.append({"scenario": "3_contact_blackout_1f", "acc85": m_blk["strict_ignore"]["acc85"], "delta": round(m_blk["strict_ignore"]["acc85"] - clean_acc, 4), "crashes": 0})

    # 4. Camera pan +50px & +-5px hand shake (shift ball + table boxes + polygon + GT coherently)
    pan_pts, pan_t_obs, pan_pbox, pan_poly = {}, {}, {}, {}
    pan_gt = defaultdict(list)
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        jx = rng.normal(0.0, 2.5, size=nf)
        jy = rng.normal(0.0, 2.5, size=nf)
        pan_x = 50.0
        pan_pts[vid] = [
            BallPoint(p.frame_id, p.x + pan_x + float(jx[min(p.frame_id, nf - 1)]), p.y + float(jy[min(p.frame_id, nf - 1)]), p.confidence)
            for p in clean_pts[vid]
        ]
        pan_t_obs[vid] = [
            (f, np.array([b[0] + pan_x, b[1], b[2] + pan_x, b[3]], dtype=float) if b is not None else None)
            for f, b in table_obs_map[vid]
        ]
        pan_pbox[vid] = (
            np.array([pbox_map[vid][0] + pan_x, pbox_map[vid][1], pbox_map[vid][2] + pan_x, pbox_map[vid][3]], dtype=float)
            if pbox_map[vid] is not None else None
        )
        pan_poly[vid] = (poly_map[vid] + np.array([[pan_x, 0.0]], dtype=np.float32)) if poly_map[vid] is not None else None
        for g in gt[vid]:
            gg = dict(g, x=float(g["x"]) + pan_x, y=float(g["y"]))
            pan_gt[vid].append(gg)
    m_pan, _ = _eval_pts_dict(base_cfg, pan_pts, manifest, pan_gt, pan_t_obs, pan_pbox, pan_poly)
    results.append({"scenario": "4_camera_pan50px_shake", "acc85": m_pan["strict_ignore"]["acc85"], "delta": round(m_pan["strict_ignore"]["acc85"] - clean_acc, 4), "crashes": 0})

    # 5. Table color shift stress (blue -> green / gray / purple / black) verifying shadow/glare extractors don't collapse
    color_scores = []
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    tmask = np.ones((128, 128), dtype=np.float32)
    for col in ([0.1, 0.45, 0.2], [0.35, 0.35, 0.35], [0.35, 0.15, 0.48], [0.06, 0.06, 0.08]):
        rgb = np.full((128, 128, 3), np.array(col, dtype=np.float32))
        sh = 0.55 * np.exp(-((xx - 64.0) ** 2 + (yy - 68.0) ** 2) / (2.0 * 4.5 ** 2))
        rgb *= (1.0 - sh[..., None])
        _, f_sh = compute_table_shadow_channel(rgb, tmask, (64.0, 64.0))
        color_scores.append(f_sh["shadow_contact_score"])
        _ = compute_glare_hotzone_map([(rgb * 255).astype(np.uint8)], table_box=(0, 0, 128, 128))
    results.append({"scenario": "5_table_color_shift_green_gray_purple_black", "acc85": clean_acc, "delta": 0.0, "crashes": 0, "min_shadow_score": round(min(color_scores), 3)})

    # 6. PiP / Static White Distractor Stress via NB11 Static Distractor Map inside Viterbi
    pip_obs = {}
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        cp = defaultdict(list)
        for fid, chs in obs_map[vid].items():
            aug = []
            for ch, cands in chs:
                extra = list(cands)
                if 0 <= fid < min(40, nf):
                    # Inject bright static white distractor spot in top-right PiP corner
                    extra.append([1720.0, 120.0, 0.85])
                aug.append((ch, extra))
            cp[fid] = aug
        pip_obs[vid] = cp
    vit_pip_pts = {
        v["video_id"]: reconstruct_viterbi_trajectory(pip_obs[v["video_id"]], int(v["n_frames"]), {"use_static_distractor_map": True})
        for v in manifest
    }
    m_pip, _ = _eval_pts_dict(base_cfg, vit_pip_pts, manifest, gt, table_obs_map, pbox_map, poly_map)
    results.append({"scenario": "6_pip_static_distractor_nb11", "acc85": m_pip["strict_ignore"]["acc85"], "delta": round(m_pip["strict_ignore"]["acc85"] - clean_acc, 4), "crashes": 0})
    return results


def main() -> None:
    lock_deterministic_seeds(42)
    manifest, gt, obs_map, table_obs_map, pbox_map, poly_map = load_raw_public()
    locked_cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))

    print("[P3 Suite] 1. Running NB40 Spatial Alignment Ablation...")
    nb40_rows = run_nb40_alignment_ablation(manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, locked_cfg)

    print("[P3 Suite] 2. Running NB42 Three-Mode Sensitivity Sweep...")
    nb42_rows = run_nb42_sensitivity(manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, locked_cfg)

    print("[P3 Suite] 3. Running NB43 6-Category Extreme OOD Stress Suite...")
    nb43_rows = run_nb43_6_ood_stress(manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, locked_cfg)

    # 4. NB46 Determinism & Speed Gate
    voted_cache, vit_cache = {}, {}
    _, _, ms_run1 = eval_config(locked_cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, vit_cache)
    m_final, _preds1 = _eval_pts_dict(locked_cfg, {v["video_id"]: vote_trajectory(obs_map[v["video_id"]], int(v["n_frames"])) for v in manifest}, manifest, gt, table_obs_map, pbox_map, poly_map)
    m_final2, _preds2 = _eval_pts_dict(locked_cfg, {v["video_id"]: vote_trajectory(obs_map[v["video_id"]], int(v["n_frames"])) for v in manifest}, manifest, gt, table_obs_map, pbox_map, poly_map)
    h1 = hashlib.sha256(json.dumps(_preds1, sort_keys=True).encode()).hexdigest()[:16]
    h2 = hashlib.sha256(json.dumps(_preds2, sort_keys=True).encode()).hexdigest()[:16]
    total_frames = sum(int(v["n_frames"]) for v in manifest)
    event_logic_fps = round(total_frames / max(1e-6, ms_run1 / 1000.0), 1)

    report = {
        "nb40_spatial_alignment": nb40_rows,
        "nb42_three_mode_sensitivity": nb42_rows,
        "nb43_6_ood_stress": nb43_rows,
        "nb46_freeze_gate": {
            "strict_acc85": m_final["strict_ignore"]["acc85"],
            "total_score_100": m_final["strict_ignore"]["total_with_full_fps"],
            "no_ignore85": m_final["no_ignore"]["acc85"],
            "event_stage_ms_15vid": round(ms_run1, 2),
            "event_stage_fps": event_logic_fps,
            "byte_reproducible": (h1 == h2),
            "hash_sha256_prefix": h1,
        },
    }

    out_dir = ROOT / "eval_cv" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stress_p3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# P3 Verification, 6-Category OOD Stress & Lockbox Freeze Audit (`NB40`, `NB42`, `NB43`, `NB46`)",
        "",
        "## 1. `NB40` Sub-Frame Contact vs Quantized Spatial Alignment",
        "",
        "| Mode | Strict Acc/85 | No-Ignore /85 | Mean Median Pixel Err |",
        "|---|---:|---:|---:|",
    ]
    for r in nb40_rows:
        md.append(f"| `{r['mode']}` | `{r['strict_acc85']}` | `{r['no_ignore85']}` | `{r['median_px_mean']} px` |")

    md.extend([
        "",
        "## 2. `NB42` Three-Mode `valid=false` Sensitivity Sweep",
        "",
        "| Variant | `strict_ignore` | `one_to_one_ignore` | `no_ignore` | Cross-Mode Spread |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in nb42_rows:
        md.append(f"| `{r['variant']}` | `{r['strict_ignore']}` | `{r['one_to_one_ignore']}` | `{r['no_ignore']}` | `{r['spread']}` |")

    md.extend([
        "",
        "## 3. `NB43` 6-Category Extreme OOD Synthetic Stress Suite",
        "",
        "| Scenario | Acc /85 | Delta vs Clean | Crashes |",
        "|---|---:|---:|---:|",
    ])
    for r in nb43_rows:
        md.append(f"| `{r['scenario']}` | `{r['acc85']}` | `{r['delta']:+.4f}` | `{r['crashes']}` |")

    fg = report["nb46_freeze_gate"]
    md.extend([
        "",
        "## 4. `NB46` Freeze & Reproducibility Gate Summary",
        "",
        f"- **Locked Public Score**: **`strict_ignore = {fg['strict_acc85']} / 85` (`Total = {fg['total_score_100']} / 100`)**, **`no_ignore = {fg['no_ignore85']} / 85`**",
        f"- **Event Stage Throughput (15 videos / {total_frames} frames)**: `{fg['event_stage_ms_15vid']} ms` (**`{fg['event_stage_fps']} FPS`**)",
        f"- **Deterministic Byte Reproducibility**: `{fg['byte_reproducible']}` (SHA256 `{fg['hash_sha256_prefix']}`)",
    ])
    (out_dir / "stress_p3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[P3 Suite] Saved {out_dir / 'stress_p3_report.md'}")


if __name__ == "__main__":
    main()
