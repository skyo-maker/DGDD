"""NB02-NB04 automated ablation, missing-1-frame stress test, and 154-video GT check."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PINGPANG_DIR = ROOT / "participant" / "pingpang"
if str(PINGPANG_DIR) not in sys.path:
    sys.path.insert(0, str(PINGPANG_DIR))

from eval_cv import ensure_cv2_stub, find_pp_train_data  # noqa: E402

ensure_cv2_stub()

from eval_cv.error_waterfall import compute_tp_error_stats, evaluate_three_modes  # noqa: E402
from participant.event_logic import BallPoint, infer_events, vote_trajectory  # noqa: E402


def load_public_cache():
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

    voted = {}
    table_obs_map = {}
    pbox_map = {}
    poly_map = {}
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        obs = defaultdict(list)
        for step, chs in enumerate(mc[vid]):
            for ch, cands in enumerate(chs):
                obs[step - 2 + ch].append((ch, cands))
        voted[vid] = vote_trajectory(obs, nf)
        table_obs = [(r["frame_id"], np.asarray(r["box"], float) if r["box"] is not None else None)
                     for r in geom_data[vid]]
        init = [b for f, b in table_obs if f <= 60 and b is not None]
        table_obs_map[vid] = table_obs
        pbox_map[vid] = np.median(init, axis=0) if init else None
        poly_map[vid] = np.asarray(polys[vid], np.float32) if polys[vid] is not None else None
    return manifest, gt, voted, table_obs_map, pbox_map, poly_map


def run_public_eval(cfg: dict, manifest, gt, voted, table_obs_map, pbox_map, poly_map, drop_offset: int | None = None):
    preds = {}
    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        pts = voted[vid]
        if drop_offset is not None:
            drop_frames = {int(g["frame_id"]) + drop_offset for g in gt[vid] if g.get("valid", True)}
            pts = [p for p in pts if p.frame_id not in drop_frames]
        events = infer_events(pts, 1920, 1080, nf, table_obs_map[vid], poly_map[vid], pbox_map[vid], cfg)
        preds[vid] = [dict(frame_id=e.frame_id, x=e.x, y=e.y) for e in events]
    modes = evaluate_three_modes(preds, manifest, gt)
    tp_err = compute_tp_error_stats(preds, manifest, gt)
    return modes, tp_err


def load_train_sample_25():
    """Load 1 representative video from each of the 25 source groups for fast GT sanity checks."""
    data_dir = find_pp_train_data()
    items = []
    seen_groups = set()
    for path in sorted((data_dir / "annotations").glob("*/*.json")):
        grp = path.parent.name
        if grp in seen_groups:
            continue
        seen_groups.add(grp)
        doc = json.loads(path.read_text(encoding="utf-8"))
        nf = int(doc["num_frames"])
        w = int(doc["frame_width"])
        h = int(doc["frame_height"])
        pts = []
        table_obs = []
        for fr in doc["frames"]:
            f = int(fr["frame_id"])
            balls = [b for a in fr["annotations"] if a["label"] == "ball" for b in a["bbox_xyxy"]]
            if len(balls) == 1:
                b = balls[0]
                pts.append(BallPoint(f, (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, 1.0))
            tbls = [b for a in fr["annotations"] if a["label"] == "table" for b in a["bbox_xyxy"]]
            if tbls and f % 20 == 0:
                tb = tbls[0]
                table_obs.append((f, np.asarray([tb[0] * 1920 / w, tb[1] * 1080 / h, tb[2] * 1920 / w, tb[3] * 1080 / h], float)))
        items.append((doc["video_id"], w, h, nf, pts, table_obs))
    return items


def main() -> int:
    base_cfg = json.loads(
        (ROOT / "participant" / "pingpang" / "participant" / "configs" / "inference.json").read_text(encoding="utf-8")
    )
    manifest, gt, voted, table_obs_map, pbox_map, poly_map = load_public_cache()
    train_items = load_train_sample_25()

    experiments: list[tuple[str, dict]] = [
        ("E0_baseline", {}),
        ("E1_nb02_round_d0.00", {"frame_round_mode": "round_delta", "frame_round_delta": 0.00}),
        ("E1_nb02_round_d0.15", {"frame_round_mode": "round_delta", "frame_round_delta": 0.15}),
        ("E1_nb02_round_d0.25", {"frame_round_mode": "round_delta", "frame_round_delta": 0.25}),
        ("E2_nb03_adapt_k2_s3.5", {"use_adaptive_window": True, "k_side_max": 2, "max_side_span": 3.5, "min_total_points": 5}),
        ("E2_nb03_adapt_k3_s3.5", {"use_adaptive_window": True, "k_side_max": 3, "max_side_span": 3.5, "min_total_points": 5}),
        ("E2_nb03_adapt_k3_s4.0", {"use_adaptive_window": True, "k_side_max": 3, "max_side_span": 4.0, "min_total_points": 5}),
        ("E3_nb04_c0.65_wls", {"min_point_confidence": 0.65, "use_wls_irls": True}),
        ("E3_nb04_c0.65_wls_loo", {"min_point_confidence": 0.65, "use_wls_irls": True, "use_loo_outlier": True}),
        ("E3_nb04_c0.60_wls", {"min_point_confidence": 0.60, "use_wls_irls": True}),
        ("E3_nb04_c0.60_wls_loo", {"min_point_confidence": 0.60, "use_wls_irls": True, "use_loo_outlier": True}),
        ("E4_comb_adapt_k2s3.5_d0.15", {
            "frame_round_mode": "round_delta", "frame_round_delta": 0.15,
            "use_adaptive_window": True, "k_side_max": 2, "max_side_span": 3.5, "min_total_points": 5,
        }),
        ("E4_comb_adapt_k2s3.5_wls_c0.65_d0.15", {
            "frame_round_mode": "round_delta", "frame_round_delta": 0.15,
            "use_adaptive_window": True, "k_side_max": 2, "max_side_span": 3.5, "min_total_points": 5,
            "min_point_confidence": 0.65, "use_wls_irls": True, "use_loo_outlier": True,
        }),
        ("E4_comb_adapt_k2s3.5_wls_c0.60_d0.15", {
            "frame_round_mode": "round_delta", "frame_round_delta": 0.15,
            "use_adaptive_window": True, "k_side_max": 2, "max_side_span": 3.5, "min_total_points": 5,
            "min_point_confidence": 0.60, "use_wls_irls": True, "use_loo_outlier": True,
        }),
    ]

    results = []
    for name, override in experiments:
        cfg = {**base_cfg, **override}
        modes, tp_err = run_public_eval(cfg, manifest, gt, voted, table_obs_map, pbox_map, poly_map)
        s = modes["strict_ignore"]
        tp_sum = sum(v["tp"] for v in s["by_angle"].values())
        fp_sum = sum(v["fp"] for v in s["by_angle"].values())
        fn_sum = sum(v["fn"] for v in s["by_angle"].values())

        # Missing-1-frame stress test across offsets (-2, -1, +1, +2)
        miss_acc85 = []
        miss_tp = []
        for off in (-2, -1, 1, 2):
            m_off, _ = run_public_eval(cfg, manifest, gt, voted, table_obs_map, pbox_map, poly_map, drop_offset=off)
            so = m_off["strict_ignore"]
            miss_acc85.append(so["acc85"])
            miss_tp.append(sum(v["tp"] for v in so["by_angle"].values()))

        # Run 25-group clean GT check only for non-rounding-only changes (reuse baseline count for E1)
        if name.startswith("E1_"):
            tr_events = results[0]["train25_gt_events"]
        else:
            tr_events = sum(len(infer_events(pts, w, h, nf, tbl_obs, None, None, cfg)) for _, w, h, nf, pts, tbl_obs in train_items)

        row = {
            "name": name,
            "override": override,
            "acc75": s["acc75"],
            "acc85": s["acc85"],
            "total_100": s["total_with_full_fps"],
            "no_ignore_acc85": modes["no_ignore"]["acc85"],
            "tp_fp_fn": [tp_sum, fp_sum, fn_sum],
            "f1_by_angle": {a: s["by_angle"][a]["f1"] for a in ("0度", "45度", "90度")},
            "frame_err_mean": {a: tp_err[a]["frame_err_mean"] for a in ("0度", "45度", "90度")},
            "miss1_mean_acc85": round(float(np.mean(miss_acc85)), 4),
            "miss1_mean_tp": round(float(np.mean(miss_tp)), 2),
            "train25_gt_events": tr_events,
        }
        print(f"done {name}: acc85={row['acc85']:.4f}, miss1={row['miss1_mean_acc85']:.4f}, tr25={tr_events}", flush=True)
        results.append(row)

    out_dir = ROOT / "eval_cv" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_p0.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# NB02-NB04 P0 Ablation & Missing-1-Frame Stress Benchmark",
        "",
        "| Experiment | Acc /85 | Total /100 | TP/FP/FN | 0° / 45° / 90° F1 | 45° / 90° FrameErrMean | Miss-1 Mean Acc/85 (TP) | 25-Grp GT Events |",
        "|---|---:|---:|---|---|---|---:|---:|",
    ]
    for r in results:
        f1s = r["f1_by_angle"]
        fem = r["frame_err_mean"]
        tff = "/".join(str(x) for x in r["tp_fp_fn"])
        md.append(
            f"| `{r['name']}` | **{r['acc85']:.4f}** | {r['total_100']:.4f} | {tff} | "
            f"{f1s['0度']:.4f} / {f1s['45度']:.4f} / {f1s['90度']:.4f} | "
            f"{fem['45度']:+.3f} / {fem['90度']:+.3f} | "
            f"{r['miss1_mean_acc85']:.4f} ({r['miss1_mean_tp']:.1f}) | {r['train25_gt_events']} |"
        )
    (out_dir / "ablation_p0.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
