"""NB10-NB20 & NB26 automated ablation benchmark on public cache, miss-1 stress, and 25-group GT."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PINGPANG_DIR = ROOT / "participant" / "pingpang"
if str(PINGPANG_DIR) not in sys.path:
    sys.path.insert(0, str(PINGPANG_DIR))

from eval_cv import ensure_cv2_stub  # noqa: E402

ensure_cv2_stub()

from eval_cv.ablation_p0 import load_train_sample_25  # noqa: E402
from eval_cv.error_waterfall import compute_tp_error_stats, evaluate_three_modes  # noqa: E402
from participant.event_logic import BallPoint, infer_events, vote_trajectory  # noqa: E402
from participant.trajectory_viterbi import reconstruct_viterbi_trajectory  # noqa: E402


def load_raw_public():
    data_dir = ROOT / "participant" / "pingpang" / "public_data"
    iter2_dir = ROOT / "dev_pingpang" / "iteration2"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["videos"]
    gt: dict[str, list[dict]] = defaultdict(list)
    for line in (data_dir / "gt_public.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gt[rec["video_id"]].append(rec)
    mc = json.loads((iter2_dir / "multichannel.json").read_text(encoding="utf-8"))
    geom_data = json.loads((iter2_dir / "dynamic_geometry.json").read_text(encoding="utf-8"))
    polys = json.loads((iter2_dir / "public_polygons.json").read_text(encoding="utf-8"))

    obs_map = {}
    table_obs_map = {}
    pbox_map = {}
    poly_map = {}
    for v in manifest:
        vid = v["video_id"]
        obs = defaultdict(list)
        for step, chs in enumerate(mc[vid]):
            for ch, cands in enumerate(chs):
                obs[step - 2 + ch].append((ch, cands))
        obs_map[vid] = obs
        table_obs = [(r["frame_id"], np.asarray(r["box"], float) if r["box"] is not None else None)
                     for r in geom_data[vid]]
        init = [b for f, b in table_obs if f <= 60 and b is not None]
        table_obs_map[vid] = table_obs
        pbox_map[vid] = np.median(init, axis=0) if init else None
        poly_map[vid] = np.asarray(polys[vid], np.float32) if polys[vid] is not None else None
    return manifest, gt, obs_map, table_obs_map, pbox_map, poly_map


def eval_config(cfg: dict, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map,
                voted_cache: dict, viterbi_cache: dict, drop_offset: int | None = None):
    use_vit = bool(cfg.get("use_viterbi_trajectory", False))
    vit_key = (
        bool(cfg.get("use_static_distractor_map", True)),
        float(cfg.get("viterbi_lambda_acc", 0.06)),
        float(cfg.get("viterbi_min_cand_conf", 0.55)),
    )
    preds = {}
    t_start = time.perf_counter()
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        if use_vit:
            if vit_key not in viterbi_cache:
                viterbi_cache[vit_key] = {}
            if vid not in viterbi_cache[vit_key]:
                viterbi_cache[vit_key][vid] = reconstruct_viterbi_trajectory(obs_map[vid], nf, cfg)
            pts = viterbi_cache[vit_key][vid]
        else:
            if vid not in voted_cache:
                voted_cache[vid] = vote_trajectory(obs_map[vid], nf)
            pts = voted_cache[vid]

        if drop_offset is not None:
            drop_frames = {int(g["frame_id"]) + drop_offset for g in gt[vid] if g.get("valid", True)}
            pts = [p for p in pts if p.frame_id not in drop_frames]

        events = infer_events(pts, 1920, 1080, nf, table_obs_map[vid], poly_map[vid], pbox_map[vid], cfg)
        preds[vid] = [dict(frame_id=e.frame_id, x=e.x, y=e.y) for e in events]
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    modes = evaluate_three_modes(preds, manifest, gt)
    tp_err = compute_tp_error_stats(preds, manifest, gt)
    return modes, tp_err, elapsed_ms


def main() -> int:
    base_cfg = json.loads(
        (ROOT / "participant" / "pingpang" / "participant" / "configs" / "inference.json").read_text(encoding="utf-8")
    )
    manifest, gt, obs_map, table_obs_map, pbox_map, poly_map = load_raw_public()
    train_items = load_train_sample_25()
    voted_cache = {}
    viterbi_cache = {}

    experiments: list[tuple[str, dict]] = [
        ("P0_locked", {}),
        ("A1_nb10_nb11_viterbi", {"use_viterbi_trajectory": True, "use_static_distractor_map": True}),
        ("A2_nb10_viterbi_no_distractor", {"use_viterbi_trajectory": True, "use_static_distractor_map": False}),
        ("A3_nb10_viterbi_conf0.45", {"use_viterbi_trajectory": True, "viterbi_min_cand_conf": 0.45}),
        ("A4_nb12_dp_bridge", {"use_dp_bridge": True}),
        ("A5_nb13_persp_gravity", {"use_perspective_gravity": True}),
        ("A6_nb13_table_scale", {"use_table_scale_norm": True}),
        ("A7_nb15_asym_curv", {"use_asymmetric_curvature": True}),
        ("A8_nb16_dual_kink_bic", {"use_dual_kink_bic": True}),
        ("A9_nb17_boundary_extrap", {"use_boundary_extrapolation": True}),
        ("A10_nb18_weak_rescue", {"use_weak_impulse_rescue": True}),
        ("A11_nb20_serve_guard", {"use_serve_toss_guard": True}),
        ("C1_vit_persp_serve", {
            "use_viterbi_trajectory": True,
            "use_static_distractor_map": True,
            "use_perspective_gravity": True,
            "use_dual_kink_bic": True,
        }),
        ("C2_nb16_dualkink_only", {
            "use_dual_kink_bic": True,
        }),
    ]

    results = []
    for name, override in experiments:
        cfg = {**base_cfg, **override}
        modes, tp_err, ms = eval_config(
            cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, viterbi_cache
        )
        s = modes["strict_ignore"]
        tp_sum = sum(v["tp"] for v in s["by_angle"].values())
        fp_sum = sum(v["fp"] for v in s["by_angle"].values())
        fn_sum = sum(v["fn"] for v in s["by_angle"].values())

        miss_acc85 = []
        miss_tp = []
        for off in (-2, -1, 1, 2):
            mo, _, _ = eval_config(
                cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map,
                voted_cache, viterbi_cache, drop_offset=off,
            )
            so = mo["strict_ignore"]
            miss_acc85.append(so["acc85"])
            miss_tp.append(sum(v["tp"] for v in so["by_angle"].values()))

        if name in ("P0_locked", "A1_nb10_nb11_viterbi", "C2_nb16_dualkink_only"):
            tr_events = sum(
                len(infer_events(pts, w, h, nf, tbl_obs, None, None, cfg))
                for _, w, h, nf, pts, tbl_obs in train_items
            )
        else:
            tr_events = None

        row = {
            "name": name,
            "override": override,
            "acc75": s["acc75"],
            "acc85": s["acc85"],
            "total_100": s["total_with_full_fps"],
            "no_ignore_acc85": modes["no_ignore"]["acc85"],
            "tp_fp_fn": [tp_sum, fp_sum, fn_sum],
            "f1_by_angle": {a: s["by_angle"][a]["f1"] for a in ("0度", "45度", "90度")},
            "miss1_mean_acc85": round(float(np.mean(miss_acc85)), 4),
            "miss1_mean_tp": round(float(np.mean(miss_tp)), 2),
            "train25_gt_events": tr_events,
            "public_15vid_ms": round(ms, 1),
        }
        tr_str = str(tr_events) if tr_events is not None else "-"
        print(
            f"{name:32s} acc85={row['acc85']:.4f} tp/fp/fn={row['tp_fp_fn']} "
            f"miss1={row['miss1_mean_acc85']:.4f} tr25={tr_str} ms={row['public_15vid_ms']}",
            flush=True,
        )
        results.append(row)

    out_dir = ROOT / "eval_cv" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_p1_traj.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# NB10-NB20 & NB26 P1 Trajectory/Physics Ablation",
        "",
        "| Experiment | Acc /85 | Total /100 | TP/FP/FN | 0° / 45° / 90° F1 | Miss-1 Mean Acc/85 (TP) | 25-Grp GT Events | 15-Vid Time (ms) |",
        "|---|---:|---:|---|---|---|---:|---:|",
    ]
    for r in results:
        f1s = r["f1_by_angle"]
        tff = "/".join(str(x) for x in r["tp_fp_fn"])
        tr_disp = str(r["train25_gt_events"]) if r["train25_gt_events"] is not None else "-"
        md.append(
            f"| `{r['name']}` | **{r['acc85']:.4f}** | {r['total_100']:.4f} | {tff} | "
            f"{f1s['0度']:.4f} / {f1s['45度']:.4f} / {f1s['90度']:.4f} | "
            f"{r['miss1_mean_acc85']:.4f} ({r['miss1_mean_tp']:.1f}) | "
            f"{tr_disp} | {r['public_15vid_ms']:.1f} |"
        )
    (out_dir / "ablation_p1_traj.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
