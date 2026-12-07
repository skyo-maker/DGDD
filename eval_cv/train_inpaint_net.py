"""NB27: Real 154-video 5-Fold GroupKFold benchmark & trainer for controlled <=5-frame TrajectoryInpaintNet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub, find_pp_train_data

ensure_cv2_stub()

from participant.inpaint_net import (
    TrajectoryInpaintNet,
    build_inpaint_window_tensor,
    physics_inpaint_short_gaps,
)
from participant.trajectory_viterbi import BallPoint


def collect_real_gap_samples(max_windows_per_video: int = 8, seed: int = 42):
    pp_dir = find_pp_train_data()
    folds_data = json.loads((ROOT / "eval_cv" / "folds_25groups.json").read_text(encoding="utf-8"))
    v2fold: dict[str, int] = folds_data["video_to_fold"]
    rng = np.random.default_rng(seed)

    X_list, Y_tgt_list, M_gap_list, Lin_err_list, Phys_err_list, Fold_list = [], [], [], [], [], []
    ann_files = sorted((pp_dir / "annotations").glob("*/*.json"))

    for jf in ann_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        vid = str(data.get("video_id", f"{jf.parent.name}_{jf.stem}"))
        fold = int(v2fold.get(vid, 0))
        w = max(1.0, float(data.get("frame_width", 1280)))
        h = max(1.0, float(data.get("frame_height", 720)))
        sx, sy = 1920.0 / w, 1080.0 / h

        f_xy: dict[int, tuple[float, float]] = {}
        for fe in data.get("frames", []):
            fid = int(fe["frame_id"])
            for ann in fe.get("annotations", []):
                if ann.get("label") == "ball" and ann.get("bbox_xyxy"):
                    b = ann["bbox_xyxy"][0]
                    f_xy[fid] = (0.5 * (b[0] + b[2]) * sx, 0.5 * (b[1] + b[3]) * sy)
                    break

        fids = sorted(f_xy.keys())
        if len(fids) < 20:
            continue

        # Find contiguous sequences of length >= 16
        sampled = 0
        for s_idx in range(0, len(fids) - 16, 8):
            if sampled >= max_windows_per_video:
                break
            start_f = fids[s_idx]
            if not all((start_f + k) in f_xy for k in range(16)):
                continue
            gap_len = int(rng.integers(1, 6))  # 1..5 frames strictly
            gap_start_off = int(rng.integers(5, 16 - 5 - gap_len + 1))
            gap_offsets = set(range(gap_start_off, gap_start_off + gap_len))

            masked_pts = []
            gt_win = np.zeros((16, 2), dtype=np.float32)
            for k in range(16):
                f_k = start_f + k
                gx, gy = f_xy[f_k]
                gt_win[k, 0], gt_win[k, 1] = gx, gy
                if k not in gap_offsets:
                    masked_pts.append(BallPoint(f_k, gx, gy, 0.95))

            pts_arr = np.asarray([[p.frame_id, p.x, p.y, p.confidence] for p in masked_pts], dtype=float)
            x_in, lin_xy, valid, ax, ay = build_inpaint_window_tensor(pts_arr, start_f, win_len=16)

            # Evaluate pure-physics baseline vs linear on the masked gap frames
            phys_pts = physics_inpaint_short_gaps(masked_pts, n_frames=start_f + 20, max_gap=5, gravity=1.5)
            phys_map = {p.frame_id: (p.x, p.y) for p in phys_pts}

            gap_mask = np.zeros(16, dtype=np.float32)
            lin_sq = []
            phys_sq = []
            for k in gap_offsets:
                gap_mask[k] = 1.0
                dx_l = lin_xy[k, 0] - gt_win[k, 0]
                dy_l = lin_xy[k, 1] - gt_win[k, 1]
                lin_sq.append(dx_l * dx_l + dy_l * dy_l)
                px, py = phys_map[start_f + k]
                phys_sq.append((px - gt_win[k, 0]) ** 2 + (py - gt_win[k, 1]) ** 2)

            tgt_rel = np.stack([(gt_win[:, 0] - ax) / 100.0, (gt_win[:, 1] - ay) / 100.0], axis=-1).T.astype(np.float32)
            X_list.append(x_in)
            Y_tgt_list.append(tgt_rel)
            M_gap_list.append(gap_mask)
            Lin_err_list.append(float(np.mean(lin_sq)))
            Phys_err_list.append(float(np.mean(phys_sq)))
            Fold_list.append(fold)
            sampled += 1

    return (
        np.stack(X_list, axis=0),
        np.stack(Y_tgt_list, axis=0),
        np.stack(M_gap_list, axis=0),
        np.asarray(Lin_err_list, dtype=np.float64),
        np.asarray(Phys_err_list, dtype=np.float64),
        np.asarray(Fold_list, dtype=int),
    )


def run_inpaint_oof_benchmark(epochs: int = 24, save_best_fold0: Path | None = None) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, Y_tgt, M_gap, lin_mse, phys_mse, folds = collect_real_gap_samples()
    nn_oof_mse = np.zeros(len(X), dtype=np.float64)
    sigma_oof = []
    err_oof = []

    t0 = time.perf_counter()
    for val_f in range(5):
        tr = folds != val_f
        va = folds == val_f
        ds = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(Y_tgt[tr]), torch.from_numpy(M_gap[tr]))
        dl = DataLoader(ds, batch_size=64, shuffle=True)
        model = TrajectoryInpaintNet(in_ch=4, hidden=32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

        model.train()
        for _ in range(epochs):
            for bx, by, bm in dl:
                bx, by, bm = bx.to(device), by.to(device), bm.to(device)
                pred_xy, log_var = model(bx)
                # Focus hetero NLL + SmoothL1 on masked gap frames plus mild reconstruction regularization
                inv_var = torch.exp(-log_var[:, 0, :])
                sq = ((pred_xy - by) ** 2).sum(dim=1) * 10000.0  # squared px error
                w = 0.15 + 0.85 * bm
                nll = 0.5 * (inv_var * ((pred_xy - by) ** 2).sum(dim=1) + log_var[:, 0, :])
                l1 = nn.functional.smooth_l1_loss(pred_xy, by, reduction="none").sum(dim=1)
                loss = ((nll + 2.0 * l1) * w).sum() / (w.sum() + 1e-6)
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        with torch.inference_mode():
            vx = torch.from_numpy(X[va]).to(device)
            p_xy, p_lv = model(vx)
            p_xy_np = p_xy.cpu().numpy() * 100.0
            t_xy_np = Y_tgt[va] * 100.0
            sig_np = np.exp(0.5 * p_lv[:, 0, :].cpu().numpy()) * 100.0
            gm = M_gap[va]
            for i in range(len(p_xy_np)):
                mask_i = gm[i] > 0.5
                sq_px = np.sum((p_xy_np[i, :, mask_i] - t_xy_np[i, :, mask_i]) ** 2, axis=1)
                nn_oof_mse[np.flatnonzero(va)[i]] = float(np.mean(sq_px))
                sigma_oof.extend(sig_np[i, mask_i].tolist())
                err_oof.extend(np.sqrt(sq_px).tolist())

        if save_best_fold0 is not None and val_f == 0:
            save_best_fold0.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.cpu().state_dict()}, str(save_best_fold0))

    elapsed_sec = time.perf_counter() - t0
    lin_rmse = float(np.sqrt(np.mean(lin_mse)))
    phys_rmse = float(np.sqrt(np.mean(phys_mse)))
    nn_rmse = float(np.sqrt(np.mean(nn_oof_mse)))
    phys_gain_pct = 100.0 * (lin_rmse - phys_rmse) / max(1e-6, lin_rmse)
    nn_gain_pct = 100.0 * (lin_rmse - nn_rmse) / max(1e-6, lin_rmse)
    corr = float(np.corrcoef(sigma_oof, err_oof)[0, 1]) if len(sigma_oof) > 10 else 0.0

    return {
        "n_windows": int(len(X)),
        "device": str(device),
        "elapsed_sec": round(elapsed_sec, 2),
        "linear_rmse_px": round(lin_rmse, 4),
        "physics_inpaint_rmse_px": round(phys_rmse, 4),
        "nn_inpaint_5fold_oof_rmse_px": round(nn_rmse, 4),
        "physics_vs_linear_reduction_pct": round(phys_gain_pct, 2),
        "nn_vs_linear_reduction_pct": round(nn_gain_pct, 2),
        "uncertainty_error_pearson_r": round(corr, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NB27 5-Fold Real TrajectoryInpaintNet Benchmark")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()
    res = run_inpaint_oof_benchmark(epochs=args.epochs, save_best_fold0=args.save)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
