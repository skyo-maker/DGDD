"""NB05: Error Waterfall attribution dashboard & 3-mode public evaluation."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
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

import cv2  # noqa: E402
from participant.event_logic import clean_trajectory_outliers, infer_events, vote_trajectory  # noqa: E402
from participant.table_detector import local_box  # noqa: E402
from participant.trajectory_viterbi import reconstruct_viterbi_trajectory  # noqa: E402


def hit(p: dict, g: dict) -> bool:
    return abs(p["frame_id"] - g["frame_id"]) <= 1 and math.hypot(p["x"] - g["x"], p["y"] - g["y"]) <= 50.0


def max_matching(preds: list[dict], gts: list[dict]) -> dict[int, int]:
    """Return mapping pred_idx -> gt_idx for maximum bipartite matching."""
    adj = [[j for j, g in enumerate(gts) if hit(p, g)] for p in preds]
    match_g: dict[int, int] = {}

    def dfs(u: int, vis: set[int]) -> bool:
        for v in adj[u]:
            if v in vis:
                continue
            vis.add(v)
            if v not in match_g or dfs(match_g[v], vis):
                match_g[v] = u
                return True
        return False

    for u in range(len(preds)):
        dfs(u, set())
    return {u: v for v, u in match_g.items()}


def evaluate_three_modes(pred_dict: dict[str, list[dict]], manifest: list[dict], gt: dict[str, list[dict]]) -> dict:
    modes = ("strict_ignore", "one_to_one_ignore", "no_ignore")
    out = {}
    for mode in modes:
        stats = defaultdict(lambda: dict(tp=0, fp=0, fn=0, ignored=0))
        for v in manifest:
            vid = v["video_id"]
            pp = pred_dict.get(vid, [])
            gg = [g for g in gt[vid] if g.get("valid", True)]
            inv = [g for g in gt[vid] if not g.get("valid", True)]
            matched = max_matching(pp, gg)
            unmatched_preds = [pp[i] for i in range(len(pp)) if i not in matched]
            if mode == "strict_ignore":
                ignored = sum(any(hit(p, g) for g in inv) for p in unmatched_preds)
            elif mode == "one_to_one_ignore":
                ignored = len(max_matching(unmatched_preds, inv))
            else:
                ignored = 0
            stats[v["angle"]]["tp"] += len(matched)
            stats[v["angle"]]["fp"] += len(unmatched_preds) - ignored
            stats[v["angle"]]["fn"] += len(gg) - len(matched)
            stats[v["angle"]]["ignored"] += ignored
        for r in stats.values():
            r["f1"] = 2 * r["tp"] / max(1, 2 * r["tp"] + r["fp"] + r["fn"])
        acc75 = 25.0 * sum(r["f1"] for r in stats.values())
        acc85 = acc75 * 85.0 / 75.0
        out[mode] = {
            "acc75": round(acc75, 4),
            "acc85": round(acc85, 4),
            "total_with_full_fps": round(acc85 + 15.0, 4),
            "by_angle": {
                k: {"tp": v["tp"], "fp": v["fp"], "fn": v["fn"], "ignored": v["ignored"], "f1": round(v["f1"], 4)}
                for k, v in stats.items()
            },
        }
    return out


def compute_tp_error_stats(pred_dict: dict[str, list[dict]], manifest: list[dict], gt: dict[str, list[dict]]) -> dict:
    """Compute signed TP frame errors (pred - gt) and pixel error medians per angle."""
    by_angle_ferr: dict[str, list[int]] = defaultdict(list)
    by_angle_perr: dict[str, list[float]] = defaultdict(list)
    for v in manifest:
        vid = v["video_id"]
        pp = pred_dict.get(vid, [])
        gg = [g for g in gt[vid] if g.get("valid", True)]
        matched = max_matching(pp, gg)
        for pi, gi in matched.items():
            by_angle_ferr[v["angle"]].append(int(pp[pi]["frame_id"]) - int(gg[gi]["frame_id"]))
            by_angle_perr[v["angle"]].append(math.hypot(pp[pi]["x"] - gg[gi]["x"], pp[pi]["y"] - gg[gi]["y"]))
    res = {}
    for angle in sorted(by_angle_ferr):
        fe = by_angle_ferr[angle]
        pe = by_angle_perr[angle]
        hist = {"-1": sum(1 for x in fe if x == -1), "0": sum(1 for x in fe if x == 0), "+1": sum(1 for x in fe if x == 1)}
        res[angle] = {
            "tp": len(fe),
            "frame_err_mean": round(float(np.mean(fe)) if fe else 0.0, 4),
            "frame_err_hist": hist,
            "pixel_err_median": round(float(np.median(pe)) if pe else 0.0, 2),
        }
    return res


def diagnose_fn(gt_item: dict, vid: str, nf: int, obs: dict, pts_voted, pts_clean: np.ndarray,
                table_obs, poly, pbox, preds: list[dict], config: dict) -> tuple[str, dict]:
    f = int(gt_item["frame_id"])
    gx, gy = float(gt_item["x"]), float(gt_item["y"])
    min_conf = float(config.get("min_point_confidence", 0.65))
    near_raw = [p for p in pts_voted if abs(p.frame_id - f) <= 3]
    near_ge_min = [p for p in near_raw if p.confidence >= min_conf]
    near_clean = pts_clean[np.abs(pts_clean[:, 0] - f) <= 3] if len(pts_clean) else np.empty((0, 3))
    n_left = int(np.count_nonzero(near_clean[:, 0] < f)) if len(near_clean) else 0
    n_right = int(np.count_nonzero(near_clean[:, 0] > f)) if len(near_clean) else 0

    detail = {
        "video_id": vid,
        "frame_id": f,
        "gt_xy": [round(gx, 1), round(gy, 1)],
        "near_raw_cnt": len(near_raw),
        "near_ge_min_cnt": len(near_ge_min),
        "near_clean_left_right": [n_left, n_right],
    }

    if len(near_ge_min) > len(near_clean):
        return "outlier_filter_removed", detail
    if len(near_raw) > len(near_ge_min) and len(near_clean) < 5:
        return f"low_conf_cliff_{min_conf:.2f}", detail
    if f <= 3 or f >= nf - 4:
        return "boundary_start_end", detail
    if len(near_clean) < 5 or n_left < 2 or n_right < 2:
        return "ball_missing_gap", detail

    # Check if a nearby prediction suppressed it or if geometry rejected it.
    if any(abs(p["frame_id"] - f) <= 3 for p in preds):
        return "nms_or_close_event_suppressed", detail

    box = local_box(table_obs, float(f)) if table_obs else None
    if box is not None and not (box[0] - 20 <= gx <= box[2] + 20 and box[1] - 20 <= gy <= box[3] + 20):
        return "table_box_outside", detail
    if poly is not None:
        stable = box is None or pbox is None or np.max(np.abs(box - pbox)) <= 60
        if stable and cv2.pointPolygonTest(poly, (gx, gy), True) < -float(config.get("polygon_margin", 20.0)):
            return "table_polygon_outside", detail
    return "weak_impulse_or_high_fit_err", detail


def diagnose_fp(pred_item: dict, vid: str, gts_all: list[dict], pts_clean: np.ndarray) -> tuple[str, dict]:
    f = int(pred_item["frame_id"])
    px, py = float(pred_item["x"]), float(pred_item["y"])
    inv_dists = [
        (abs(f - g["frame_id"]), round(math.hypot(px - g["x"], py - g["y"]), 1), g["frame_id"])
        for g in gts_all if not g.get("valid", True)
    ]
    valid_dists = [
        (abs(f - g["frame_id"]), round(math.hypot(px - g["x"], py - g["y"]), 1), g["frame_id"])
        for g in gts_all if g.get("valid", True)
    ]
    detail = {
        "video_id": vid,
        "frame_id": f,
        "pred_xy": [round(px, 1), round(py, 1)],
    }
    if inv_dists and min(inv_dists, key=lambda x: (x[0], x[1]))[0] <= 4:
        detail["nearest_invalid"] = min(inv_dists, key=lambda x: (x[0], x[1]))
        return "near_valid_false_boundary", detail
    if valid_dists and min(valid_dists, key=lambda x: (x[0], x[1]))[0] <= 6:
        detail["nearest_valid"] = min(valid_dists, key=lambda x: (x[0], x[1]))
        return "short_gap_racket_hit_after_bounce", detail
    if f <= 8 or (len(pts_clean) and f - pts_clean[0, 0] <= 6):
        return "pre_rally_toss_or_hand_bounce", detail
    return "racket_hit_or_serve_toss_visual_needed", detail


def main() -> int:
    ap = argparse.ArgumentParser(description="NB05 Error Waterfall on cached public_data predictions.")
    ap.add_argument("--config-json", default=None, help="Optional JSON config override (defaults to participant/configs/inference.json)")
    ap.add_argument("--out-dir", default=str(ROOT / "eval_cv" / "outputs"))
    args = ap.parse_args()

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

    cfg_path = Path(args.config_json) if args.config_json else (
        ROOT / "participant" / "pingpang" / "participant" / "configs" / "inference.json"
    )
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    preds: dict[str, list[dict]] = {}
    fn_records: list[dict] = []
    fp_records: list[dict] = []
    fn_causes = Counter()
    fp_causes = Counter()

    for v in manifest:
        vid = v["video_id"]
        nf = int(v["n_frames"])
        obs = defaultdict(list)
        for step, chs in enumerate(mc[vid]):
            for ch, cands in enumerate(chs):
                obs[step - 2 + ch].append((ch, cands))
        if config.get("use_viterbi_trajectory", False):
            pts = reconstruct_viterbi_trajectory(obs, nf, config)
        else:
            pts = vote_trajectory(obs, nf)
        table_obs = [(r["frame_id"], np.asarray(r["box"], float) if r["box"] is not None else None)
                     for r in geom_data[vid]]
        init = [b for f, b in table_obs if f <= 60 and b is not None]
        pbox = np.median(init, axis=0) if init else None
        poly = np.asarray(polys[vid], np.float32) if polys[vid] is not None else None
        events = infer_events(pts, 1920, 1080, nf, table_obs, poly, pbox, config)
        pp = [dict(frame_id=e.frame_id, x=e.x, y=e.y) for e in events]
        preds[vid] = pp

        gg_valid = [g for g in gt[vid] if g.get("valid", True)]
        gg_inv = [g for g in gt[vid] if not g.get("valid", True)]
        matched = max_matching(pp, gg_valid)
        matched_gt_idxs = set(matched.values())

        min_conf = float(config.get("min_point_confidence", 0.65))
        pts_arr = np.asarray(
            [(p.frame_id, p.x, p.y) for p in sorted(pts, key=lambda p: p.frame_id)
             if p.confidence >= min_conf and np.isfinite([p.x, p.y]).all()],
            dtype=float,
        )
        pts_clean = clean_trajectory_outliers(
            pts_arr,
            float(config.get("outlier_max_deviation", 90.0)),
            float(config.get("outlier_jump_ratio", 2.5)),
        )

        for j, g in enumerate(gg_valid):
            if j not in matched_gt_idxs:
                cause, detail = diagnose_fn(g, vid, nf, obs, pts, pts_clean, table_obs, poly, pbox, pp, config)
                fn_causes[cause] += 1
                fn_records.append({"angle": v["angle"], "cause": cause, **detail})

        for i, p in enumerate(pp):
            if i in matched:
                continue
            if any(hit(p, g) for g in gg_inv):
                continue
            cause, detail = diagnose_fp(p, vid, gt[vid], pts_clean)
            fp_causes[cause] += 1
            fp_records.append({"angle": v["angle"], "cause": cause, **detail})

    modes_res = evaluate_three_modes(preds, manifest, gt)
    tp_err_stats = compute_tp_error_stats(preds, manifest, gt)
    report = {
        "config": config,
        "metrics_three_modes": modes_res,
        "tp_error_stats": tp_err_stats,
        "fn_total": len(fn_records),
        "fp_total": len(fp_records),
        "fn_waterfall": dict(fn_causes.most_common()),
        "fp_waterfall": dict(fp_causes.most_common()),
        "fn_details": fn_records,
        "fp_details": fp_records,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "waterfall_baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# NB05 Error Waterfall Report (Public Set Cached Evaluation)",
        "",
        "## 1. Three-Mode `valid=false` Metrics",
        "",
        "| Mode | Acc /75 | Acc /85 | Total (+15 FPS) | 0° F1 | 45° F1 | 90° F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in modes_res.items():
        ba = m["by_angle"]
        md_lines.append(
            f"| `{mode}` | {m['acc75']:.4f} | **{m['acc85']:.4f}** | **{m['total_with_full_fps']:.4f}** | "
            f"{ba['0度']['f1']:.4f} ({ba['0度']['tp']}/{ba['0度']['fp']}/{ba['0度']['fn']}) | "
            f"{ba['45度']['f1']:.4f} ({ba['45度']['tp']}/{ba['45度']['fp']}/{ba['45度']['fn']}) | "
            f"{ba['90度']['f1']:.4f} ({ba['90度']['tp']}/{ba['90度']['fp']}/{ba['90度']['fn']}) |"
        )
    md_lines.extend([
        "",
        f"## 2. False Negatives Waterfall (Total FN = {len(fn_records)})",
        "",
        "| Cause | Count | Items |",
        "|---|---:|---|",
    ])
    for cause, cnt in fn_causes.most_common():
        items = ", ".join(f"`{r['video_id']} f={r['frame_id']}` ({r['angle']})" for r in fn_records if r["cause"] == cause)
        md_lines.append(f"| `{cause}` | {cnt} | {items} |")

    md_lines.extend([
        "",
        f"## 3. False Positives Waterfall (Total FP = {len(fp_records)})",
        "",
        "| Cause | Count | Items |",
        "|---|---:|---|",
    ])
    for cause, cnt in fp_causes.most_common():
        items = ", ".join(f"`{r['video_id']} f={r['frame_id']}` ({r['angle']})" for r in fp_records if r["cause"] == cause)
        md_lines.append(f"| `{cause}` | {cnt} | {items} |")

    md_lines.extend([
        "",
        "## 4. TP Signed Frame & Pixel Error Distribution (pred - gt)",
        "",
        "| Angle | TP | Frame Err Mean | Hist (-1 / 0 / +1) | Pixel Err Median |",
        "|---|---:|---:|---|---:|",
    ])
    for angle, st in tp_err_stats.items():
        h = st["frame_err_hist"]
        md_lines.append(
            f"| {angle} | {st['tp']} | `{st['frame_err_mean']:+.4f}` | `{h['-1']} / {h['0']} / {h['+1']}` | {st['pixel_err_median']:.2f} px |"
        )

    (out_dir / "waterfall_baseline.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    s = modes_res["strict_ignore"]
    print(f"[NB05] strict_ignore: acc75={s['acc75']:.4f} | acc85={s['acc85']:.4f} | total(+15FPS)={s['total_with_full_fps']:.4f}")
    print(f"       by_angle: {s['by_angle']}")
    print(f"       tp_err: {tp_err_stats}")
    print(f"       one_to_one_ignore={modes_res['one_to_one_ignore']['acc85']:.4f} | no_ignore={modes_res['no_ignore']['acc85']:.4f}")
    print(f"[NB05] FN ({len(fn_records)}): {dict(fn_causes)}")
    print(f"[NB05] FP ({len(fp_records)}): {dict(fp_causes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
