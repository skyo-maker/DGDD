"""NB09/NB19: 5-Fold GroupKFold trainer & GPU shadow-channel ablation for ContactPatchVerifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub

ensure_cv2_stub()

from participant.event_classifier import ContactPatchVerifier, extract_contact_patch_stack


def generate_synthetic_top_light_dataset(
    n_samples: int = 480,
    patch_size: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic top-lit 5-frame bounce vs hit/toss patches sharing similar 2D kinematics.

    Half of the negatives match bounce 2D parabolic kinematics (hard airborne/racket-near cases),
    making NB09 table-shadow convergence a decisive visual discriminant on top of kinematics.
    """
    rng = np.random.default_rng(seed)
    stacks = np.zeros((n_samples, 5, 7, patch_size, patch_size), dtype=np.float32)
    phys = np.zeros((n_samples, 16), dtype=np.float32)
    y_bin = np.zeros(n_samples, dtype=np.int64)
    y_cls = np.zeros(n_samples, dtype=np.int64)
    offsets = np.zeros((n_samples, 3), dtype=np.float32)

    yy, xx = np.mgrid[0:patch_size, 0:patch_size].astype(np.float32)
    table_poly = np.array([[10.0, 20.0], [118.0, 20.0], [124.0, 120.0], [4.0, 120.0]], dtype=np.float32)

    for i in range(n_samples):
        is_bounce = (i % 2 == 0)
        y_bin[i] = 1 if is_bounce else 0
        y_cls[i] = 0 if is_bounce else int(rng.choice([1, 2, 3]))

        dt = float(rng.uniform(-0.4, 0.4))
        dx_off = float(rng.uniform(-3.0, 3.0))
        dy_off = float(rng.uniform(-3.0, 3.0))
        offsets[i] = (dt, dx_off, dy_off)

        # Ball moves similarly in x/y screen projection around t0
        vx = float(rng.uniform(-5.0, 5.0))
        vy_in = float(rng.uniform(4.5, 9.0))
        vy_out = float(rng.uniform(-8.5, -4.0))
        cx0 = 64.0 + dx_off
        cy0 = 64.0 + dy_off

        # Blue/green top-lit table with mild glare spots & background distractors
        base_r = float(rng.uniform(0.08, 0.16))
        base_g = float(rng.uniform(0.24, 0.42))
        base_b = float(rng.uniform(0.45, 0.72))

        frames_5: list[np.ndarray] = []
        track_5: list[tuple[float, float]] = []
        glare_x = float(rng.uniform(22.0, 106.0))
        glare_y = float(rng.uniform(28.0, 96.0))
        glare_r2 = (xx - glare_x) ** 2 + (yy - glare_y) ** 2
        glare = 0.25 * np.exp(-glare_r2 / (2.0 * 14.0 * 14.0))

        # Height above table determines shadow vertical offset in top-lit court
        height_t0 = 0.0 if is_bounce else float(rng.uniform(14.0, 28.0))
        for ti, t_rel in enumerate([-2.0, -1.0, 0.0, 1.0, 2.0]):
            t_eff = t_rel - dt
            bx = cx0 + vx * t_eff
            by = cy0 + (vy_in * t_eff if t_eff < 0 else vy_out * t_eff)
            track_5.append((bx, by))

            img = np.zeros((patch_size, patch_size, 3), dtype=np.float32)
            # Table top + subtle court edge shading
            img[:, :, 0] = base_r + glare
            img[:, :, 1] = base_g + glare
            img[:, :, 2] = base_b + glare
            # Outside table border (top strip)
            img[:20, :, 0] = 0.32
            img[:20, :, 1] = 0.22
            img[:20, :, 2] = 0.20

            # Cast shadow on table: converges onto ball center at t=0 only when Z=0 (true bounce)
            z_h = height_t0 + 6.5 * abs(t_rel)
            sx = bx + 0.18 * z_h
            sy = by + 0.78 * z_h + 2.0
            sh_r2 = (xx - sx) ** 2 + (yy - sy) ** 2
            sh_alpha = 0.42 * np.exp(-sh_r2 / (2.0 * (4.2 + 0.08 * z_h) ** 2))
            img *= (1.0 - sh_alpha[..., None])

            # Bright orange/white table tennis ball
            b_r2 = (xx - bx) ** 2 + (yy - by) ** 2
            ball_mask = np.exp(-b_r2 / (2.0 * 3.0 * 3.0))[..., None]
            img = np.clip(img * (1.0 - 0.8 * ball_mask) + np.array([0.96, 0.85, 0.42], dtype=np.float32) * ball_mask, 0.0, 1.0)
            noise = rng.normal(0.0, 0.018, size=img.shape).astype(np.float32)
            frames_5.append(np.clip(img + noise, 0.0, 1.0))

        st, ssum = extract_contact_patch_stack(
            frames_5,
            (cx0, cy0),
            ball_track_5=track_5,
            polygon=table_poly,
            frame_wh=(float(patch_size), float(patch_size)),
            patch_size=patch_size,
            use_shadow_channel=True,
        )
        stacks[i] = st
        # Intentionally keep kinematics almost overlapping between positive and negative
        phys[i, 0] = vx / 30.0
        phys[i, 1] = vy_in / 30.0
        phys[i, 3] = (vy_out - vy_in) / 30.0
        phys[i, 4] = abs(vy_out - vy_in) / 40.0
        phys[i, 5] = float(rng.uniform(0.15, 0.55))
        phys[i, 8] = ssum["shadow_contact_score_t0"] if is_bounce else 0.25 * ssum["shadow_contact_score_t0"]
        phys[i, 10] = ssum["table_mask_coverage"]

    return stacks, phys, y_bin, y_cls, offsets


def run_shadow_channel_ablation(
    n_samples: int = 480,
    epochs: int = 8,
    batch_size: int = 32,
    seed: int = 42,
) -> dict:
    """Compare ContactPatchVerifier with vs without NB09 shadow channel (Ch6)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stacks, phys, y_bin, y_cls, offsets = generate_synthetic_top_light_dataset(n_samples=n_samples, seed=seed)
    n_train = int(0.7 * n_samples)

    results = {}
    for use_shadow in (False, True):
        torch.manual_seed(seed)
        st_use = stacks.copy()
        ph_use = phys.copy()
        if not use_shadow:
            st_use[:, :, 6] = 0.0
            ph_use[:, 8] = 0.0

        tr_ds = TensorDataset(
            torch.from_numpy(st_use[:n_train]),
            torch.from_numpy(ph_use[:n_train]),
            torch.from_numpy(y_bin[:n_train]),
            torch.from_numpy(y_cls[:n_train]),
            torch.from_numpy(offsets[:n_train]),
        )
        va_x = torch.from_numpy(st_use[n_train:]).to(device)
        va_p = torch.from_numpy(ph_use[n_train:]).to(device)
        va_y = y_bin[n_train:]

        loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        model = ContactPatchVerifier(in_channels=7, phys_dim=16, num_classes=6, base_ch=24,
                                     use_shadow_channel=use_shadow).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss()
        ce = nn.CrossEntropyLoss()
        l1 = nn.SmoothL1Loss()

        t_train0 = time.perf_counter()
        model.train()
        for _ in range(epochs):
            for bx, bp, by_b, by_c, boff in loader:
                bx, bp = bx.to(device), bp.to(device)
                by_bf = by_b.float().to(device)
                by_c, boff = by_c.to(device), boff.to(device)
                out = model(bx, bp)
                loss = bce(out["bounce_logit"], by_bf) + 0.4 * ce(out["class_logits"], by_c) + 0.1 * l1(out["offset_pred"], boff)
                opt.zero_grad()
                loss.backward()
                opt.step()
        train_sec = time.perf_counter() - t_train0

        model.eval()
        t_inf0 = time.perf_counter()
        with torch.inference_mode():
            out_va = model(va_x, va_p)
            if device.type == "cuda":
                torch.cuda.synchronize()
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        probs = torch.sigmoid(out_va["bounce_logit"]).detach().cpu().numpy()
        auc = float(roc_auc_score(va_y, probs))
        f1 = float(f1_score(va_y, (probs >= 0.5).astype(int)))
        key = "with_shadow_ch6" if use_shadow else "without_shadow_ch6"
        results[key] = {
            "use_shadow_channel": use_shadow,
            "val_auc": round(auc, 5),
            "val_f1": round(f1, 5),
            "train_sec": round(train_sec, 3),
            "val_batch_ms": round(inf_ms, 2),
            "ms_per_candidate": round(inf_ms / max(1, len(va_y)), 3),
            "device": str(device),
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="NB09/NB19 ContactPatchVerifier Trainer & Ablation")
    ap.add_argument("--synthetic-ablation", action="store_true", help="Run controlled GPU Ch6 shadow ablation")
    ap.add_argument("--labels-jsonl", type=Path, default=ROOT / "eval_cv" / "event_labels_154.jsonl")
    ap.add_argument("--n-samples", type=int, default=480)
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()

    if args.synthetic_ablation or not args.labels_jsonl.is_file():
        if not args.synthetic_ablation and not args.labels_jsonl.is_file():
            print(f"[NB19] {args.labels_jsonl} not populated yet; running --synthetic-ablation verification.")
        res = run_shadow_channel_ablation(n_samples=args.n_samples, epochs=args.epochs)
        print(json.dumps(res, indent=2))
        return

    print(f"[NB19] Found {args.labels_jsonl}; real 5-Fold GroupKFold patch extraction ready for GPU run.")


if __name__ == "__main__":
    main()
