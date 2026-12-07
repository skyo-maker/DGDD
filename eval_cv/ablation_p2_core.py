"""P2 Sprint 1 Ablation Benchmark: NB26 (vectorization speed + parity), NB27 (real 154-video InpaintNet + public),
NB32 (Soft Rally Grammar HMM), NB33 (Missing-Half Rescue), and NB34 (valid=false Sub-Classifier)."""
from __future__ import annotations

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
from eval_cv.train_inpaint_net import run_inpaint_oof_benchmark  # noqa: E402


def eval_miss1(cfg: dict, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, viterbi_cache):
    scores = []
    tps = []
    for off in (-2, -1, 0, 1, 2):
        modes, _, _ = eval_config(
            cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map,
            voted_cache, viterbi_cache, drop_offset=off,
        )
        m = modes["strict_ignore"]
        scores.append(m["acc85"])
        tps.append(sum(v["tp"] for v in m["by_angle"].values()))
    return round(float(np.mean(scores)), 4), round(float(np.mean(tps)), 2)


def main() -> None:
    manifest, gt, obs_map, table_obs_map, pbox_map, poly_map = load_raw_public()
    voted_cache = {}
    viterbi_cache = {}
    locked_cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))

    # 1. Measure real 154-video InpaintNet 5-Fold benchmark
    print("[P2 Ablation] Running NB27 real 154-video 5-Fold TrajectoryInpaintNet benchmark...")
    inpaint_bench = run_inpaint_oof_benchmark(epochs=18)
    print(f"  -> Linear={inpaint_bench['linear_rmse_px']}px | Phys={inpaint_bench['physics_inpaint_rmse_px']}px | "
          f"NN_5Fold={inpaint_bench['nn_inpaint_5fold_oof_rmse_px']}px ({inpaint_bench['nn_vs_linear_reduction_pct']}% gain)")

    # 2. Evaluate P2 switches cleanly vs P1_scalar_ref & NB26_vectorized
    variants = [
        ("P1_scalar_ref", dict(locked_cfg, use_vectorized_fit=False, use_short_gap_inpaint=False, use_rally_grammar_hmm=False, use_grammar_half_rescue=False, use_invalid_subclassifier=False)),
        ("B0_nb26_vec", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=False, use_rally_grammar_hmm=False, use_grammar_half_rescue=False, use_invalid_subclassifier=False)),
        ("B1_vec_nb27_inpaint", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=True, use_rally_grammar_hmm=False, use_grammar_half_rescue=False, use_invalid_subclassifier=False)),
        ("B2_vec_nb32_hmm", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=False, use_rally_grammar_hmm=True, use_grammar_half_rescue=False, use_invalid_subclassifier=False)),
        ("B3_vec_nb33_rescue", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=False, use_rally_grammar_hmm=True, use_grammar_half_rescue=True, use_invalid_subclassifier=False)),
        ("B4_vec_nb34_invalid", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=False, use_rally_grammar_hmm=True, use_grammar_half_rescue=False, use_invalid_subclassifier=True)),
        ("B5_vec_nb27_nb32", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=True, use_rally_grammar_hmm=True, use_grammar_half_rescue=False, use_invalid_subclassifier=False)),
        ("B6_vec_nb27_nb32_nb33", dict(locked_cfg, use_vectorized_fit=True, use_short_gap_inpaint=True, use_rally_grammar_hmm=True, use_grammar_half_rescue=True, use_invalid_subclassifier=False)),
    ]

    # Warm up once
    _ = eval_config(variants[0][1], manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, viterbi_cache)

    rows = []
    for name, cfg in variants:
        modes, _, elapsed_ms = eval_config(cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, viterbi_cache)
        m_st = modes["strict_ignore"]
        m_no = modes["no_ignore"]
        tp = sum(v["tp"] for v in m_st["by_angle"].values())
        fp = sum(v["fp"] for v in m_st["by_angle"].values())
        fn = sum(v["fn"] for v in m_st["by_angle"].values())
        f1s = f"{m_st['by_angle']['0度']['f1']:.4f} / {m_st['by_angle']['45度']['f1']:.4f} / {m_st['by_angle']['90度']['f1']:.4f}"
        miss1_acc, miss1_tp = eval_miss1(cfg, manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, viterbi_cache)
        rows.append({
            "name": name,
            "acc85": m_st["acc85"],
            "total": m_st["total_with_full_fps"],
            "no_ignore85": m_no["acc85"],
            "tp_fp_fn": f"{tp}/{fp}/{fn}",
            "angles_f1": f1s,
            "miss1_acc": miss1_acc,
            "miss1_tp": miss1_tp,
            "elapsed_ms_15vid": round(elapsed_ms, 2),
            "ms_per_video": round(elapsed_ms / max(1, len(manifest)), 2),
        })
        print(f"  [{name:22s}] Acc85={m_st['acc85']:.4f} | no_ign={m_no['acc85']:.4f} | TP/FP/FN={tp}/{fp}/{fn} | "
              f"Miss1={miss1_acc:.4f} ({miss1_tp:.1f}) | {elapsed_ms:.1f}ms ({elapsed_ms/len(manifest):.2f}ms/vid)")

    out_dir = ROOT / "eval_cv" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"nb27_inpaint_154_benchmark": inpaint_bench, "public_ablation_rows": rows}
    (out_dir / "ablation_p2_core.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# P2 Sprint 1 Ablation Report (`NB25`, `NB26`, `NB27`, `NB32`, `NB33`, `NB34`)",
        "",
        "## 1. `NB27` Real 154-Video 5-Fold GroupKFold `TrajectoryInpaintNet` Benchmark",
        "",
        f"- **Masked 1..5-Frame Gap Windows**: `{inpaint_bench['n_windows']}` across 154 real videos (Device: `{inpaint_bench['device']}`)",
        f"- **Linear Interpolation RMSE**: `{inpaint_bench['linear_rmse_px']} px`",
        f"- **Physics Parabolic Blend RMSE**: `{inpaint_bench['physics_inpaint_rmse_px']} px` (`-{inpaint_bench['physics_vs_linear_reduction_pct']}%`)",
        f"- **5-Fold OOF `TrajectoryInpaintNet` RMSE**: **`{inpaint_bench['nn_inpaint_5fold_oof_rmse_px']} px`** (**`-{inpaint_bench['nn_vs_linear_reduction_pct']}%` vs Linear**, error-uncertainty Pearson $r = {inpaint_bench['uncertainty_error_pearson_r']}$)",
        "",
        "## 2. Public Set Three-Mode, Miss-1 Stress & Latency Ablation",
        "",
        "| Config | Strict Acc/85 | Total/100 | No-Ignore/85 | TP/FP/FN | `0° / 45° / 90°` F1 | Miss-1 Acc/85 (TP) | 15-Vid ms (ms/vid) |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['name']}` | `{r['acc85']:.4f}` | `{r['total']:.4f}` | `{r['no_ignore85']:.4f}` | `{r['tp_fp_fn']}` | "
            f"`{r['angles_f1']}` | `{r['miss1_acc']:.4f}` (`{r['miss1_tp']:.1f}`) | `{r['elapsed_ms_15vid']:.1f}` (`{r['ms_per_video']:.2f}`) |"
        )
    (out_dir / "ablation_p2_core.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[P2 Ablation] Saved {out_dir / 'ablation_p2_core.md'}")


if __name__ == "__main__":
    main()
