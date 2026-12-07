"""P1 Multimodal Offline Ablation Suite (NB07-NB09, NB19, NB21-NB24).

Runs:
  Exp A: Real pp_train_data 154-video evaluation of NB07 stride interpolation, NB08 closed-set tracking
         & dominant hand inference, NB21/NB22/NB23 interaction/torso/wrist separability (5-Fold GroupKFold OOF).
  Exp B: GPU RTX 5060 controlled ablation of NB09 Table Shadow Convergence Channel (Ch6) inside NB19 ContactPatchVerifier.
  Exp C: NB24 10 kHz Butterworth + 64-Mel AcousticContactCNN under clean, mandatory degradations (10dB white,
         0dB speech, 8m reverb), +-15ms sync, and +-100ms desync / clutter auto-mute stress tests.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub, find_pp_train_data
from eval_cv.train_event_patch import run_shadow_channel_ablation

ensure_cv2_stub()

from participant.audio_verifier import (
    AcousticContactCNN,
    AudioVerifier,
    augment_audio_degradation,
    extract_mel_patch,
)
from participant.event_logic import BallPoint
from participant.player_context import (
    ClosedSetPlayerTracker,
    PlayerDet,
    extract_player_context_features,
    infer_dominant_hands,
)


def _gt_box_center(box) -> tuple[float, float]:
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def run_exp_a_real_154_player_context() -> dict:
    """Exp A: Run NB07/NB08/NB21/NB22/NB23 on all 154 real pp_train_data videos (GT annotations)."""
    pp_dir = find_pp_train_data()
    folds_data = json.loads((ROOT / "eval_cv" / "folds_25groups.json").read_text(encoding="utf-8"))
    v2fold: dict[str, int] = folds_data["video_to_fold"]
    ann_files = sorted((pp_dir / "annotations").glob("*/*.json"))

    tracker = ClosedSetPlayerTracker(max_players=4)
    total_frames = 0
    total_player_tracks = 0
    doubles_videos = 0
    side_switches = 0
    profiles_locked = 0
    left_hand_est = 0

    X_rows: list[list[float]] = []
    y_rows: list[int] = []  # 1 = deep-table upward-deflection kink, 0 = outside-table / near-player strike kink
    fold_rows: list[int] = []
    feat_names = [
        "wrist_repulsion_score",
        "min_wrist_norm_dist",
        "wrist_swing_accel_norm",
        "min_toss_wrist_norm_dist",
        "ball_to_racket_dist_norm",
        "approach_dot",
        "is_racket_hit_prob",
        "min_torso_norm_dist",
        "in_torso_bbox",
        "torso_overlap_ratio",
        "occlusion_passage_flag",
    ]

    t0 = time.perf_counter()
    for jf in ann_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        vid = str(data.get("video_id", f"{jf.parent.name}_{jf.stem}"))
        fold = int(v2fold.get(vid, 0))
        w = max(1.0, float(data.get("frame_width", 1280)))
        h = max(1.0, float(data.get("frame_height", 720)))
        sx, sy = 1920.0 / w, 1080.0 / h
        n_frames = int(data.get("num_frames", len(data.get("frames", []))))
        total_frames += n_frames

        p_obs: dict[int, list[PlayerDet]] = {}
        t_obs: list[tuple[int, np.ndarray]] = []
        ball_pts: list[BallPoint] = []
        max_p_count = 0

        for fe in data.get("frames", []):
            fid = int(fe["frame_id"])
            p_dets: list[PlayerDet] = []
            for ann in fe.get("annotations", []):
                lbl = ann.get("label")
                boxes = ann.get("bbox_xyxy", [])
                if lbl == "player":
                    max_p_count = max(max_p_count, len(boxes))
                    if fid % 3 == 0:  # Simulate NB07 3-frame stride
                        for b in boxes:
                            p_dets.append(PlayerDet((b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), 0.99, 0, "player"))
                elif lbl == "table" and boxes and (fid % 20 == 0):
                    b = boxes[0]
                    t_obs.append((fid, np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], dtype=float)))
                elif lbl == "ball" and boxes:
                    bx, by = _gt_box_center(boxes[0])
                    ball_pts.append(BallPoint(fid, bx * sx, by * sy, 1.0))
            if p_dets:
                p_obs[fid] = p_dets

        if max_p_count >= 3:
            doubles_videos += 1
        tracks = tracker.track_sequence(p_obs, table_observations=t_obs, n_frames=n_frames, max_interp_gap=6)
        tbox = np.median(np.vstack([b for _, b in t_obs]), axis=0) if t_obs else None
        profs = infer_dominant_hands(tracks, ball_pts, table_box=tuple(tbox) if tbox is not None else None)
        profiles_locked += len(profs)
        left_hand_est += sum(1 for pr in profs.values() if pr.dominant_hand == "left")

        for f in range(n_frames):
            total_player_tracks += len(tracks.get(f, []))
            if f > 0:
                prev_sides = {pt.track_id: pt.court_side for pt in tracks.get(f - 1, [])}
                for pt in tracks.get(f, []):
                    if pt.track_id in prev_sides and pt.court_side != prev_sides[pt.track_id]:
                        side_switches += 1

        if tbox is None or len(ball_pts) < 5:
            continue
        tw = max(1.0, float(tbox[2] - tbox[0]))
        th = max(1.0, float(tbox[3] - tbox[1]))

        # Mine geometric ball velocity deflection kinks (pure ball+table kinematics, independent of player context)
        for a, b, c in zip(ball_pts, ball_pts[1:], ball_pts[2:]):
            if b.frame_id - a.frame_id != 1 or c.frame_id - b.frame_id != 1:
                continue
            dvx = (c.x - b.x) - (b.x - a.x)
            dvy = (c.y - b.y) - (b.y - a.y)
            if math.hypot(dvx, dvy) < 12.0:
                continue
            # Clean court-interior downward->upward bounce kink vs outside-table hit kink
            in_deep_table = (
                tbox[0] + 0.08 * tw <= b.x <= tbox[2] - 0.08 * tw
                and tbox[1] + 0.08 * th <= b.y <= tbox[3] - 0.08 * th
                and dvy < -8.0
            )
            outside_table = (
                b.x < tbox[0] - 0.08 * tw
                or b.x > tbox[2] + 0.08 * tw
                or b.y < tbox[1] - 0.08 * th
                or b.y > tbox[3] + 0.08 * th
            )
            if not (in_deep_table or outside_table):
                continue
            feats = extract_player_context_features(
                tracks, profs, ball_pts, float(b.frame_id), float(b.x), float(b.y),
                vx=b.x - a.x, vy=b.y - a.y, dx=dvx, dy=dvy, table_box=tuple(tbox),
            )
            X_rows.append([feats[k] for k in feat_names])
            y_rows.append(1 if in_deep_table else 0)
            fold_rows.append(fold)

    elapsed_sec = time.perf_counter() - t0
    X = np.asarray(X_rows, dtype=float)
    y = np.asarray(y_rows, dtype=int)
    folds_arr = np.asarray(fold_rows, dtype=int)

    # 5-Fold GroupKFold OOF evaluation (LogisticRegression + single-feature AUCs)
    oof_probs = np.zeros(len(y), dtype=float)
    for val_f in range(5):
        tr = folds_arr != val_f
        va = folds_arr == val_f
        if np.any(va) and len(np.unique(y[tr])) == 2:
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(X[tr])
            x_va = scaler.transform(X[va])
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(x_tr, y[tr])
            oof_probs[va] = clf.predict_proba(x_va)[:, 1]

    oof_auc = float(roc_auc_score(y, oof_probs))
    oof_f1 = float(f1_score(y, (oof_probs >= 0.5).astype(int)))
    single_aucs = {}
    for j, name in enumerate(feat_names):
        col = X[:, j]
        if np.ptp(col) > 1e-8:
            auc_pos = roc_auc_score(y, col)
            single_aucs[name] = round(float(max(auc_pos, 1.0 - auc_pos)), 4)

    return {
        "n_videos": len(ann_files),
        "doubles_videos": doubles_videos,
        "total_frames": total_frames,
        "total_interpolated_player_boxes": total_player_tracks,
        "court_side_switches": side_switches,
        "profiles_locked": profiles_locked,
        "left_handed_estimated": left_hand_est,
        "elapsed_sec": round(elapsed_sec, 3),
        "ms_per_video": round(1000.0 * elapsed_sec / max(1, len(ann_files)), 2),
        "kinks_total": int(len(y)),
        "kinks_in_table": int(np.sum(y == 1)),
        "kinks_outside_table": int(np.sum(y == 0)),
        "oof_player_context_auc": round(oof_auc, 5),
        "oof_player_context_f1": round(oof_f1, 5),
        "single_feature_abs_aucs": single_aucs,
        "mean_wrist_repulsion_in_table": round(float(np.mean(X[y == 1, 0])), 4),
        "mean_wrist_repulsion_outside_table": round(float(np.mean(X[y == 0, 0])), 4),
    }


def _gen_acoustic_dataset(n_samples: int = 240, sr: int = 44100, degraded: bool = False, seed: int = 11):
    rng = np.random.default_rng(seed)
    mels = []
    labels = []
    dur = 0.20
    t = np.arange(int(dur * sr), dtype=np.float64) / float(sr)
    for i in range(n_samples):
        cls = i % 3  # 0=bounce, 1=racket_hit, 2=noise_other
        wav = rng.normal(0.0, 0.008, size=t.size)
        tau = np.maximum(0.0, t - 0.10)
        mask = (t >= 0.10)
        if cls == 0:
            # Bounce: sharp 12-16 kHz wood-composite crisp ping + fast decay
            f1 = rng.uniform(11800.0, 15800.0)
            wav[mask] += 0.70 * np.exp(-tau[mask] / 0.0035) * np.sin(2.0 * np.pi * f1 * tau[mask])
        elif cls == 1:
            # Racket hit: lower 3.5-7.5 kHz rubber-blade thump + longer decay
            f1 = rng.uniform(3200.0, 6800.0)
            wav[mask] += 0.75 * np.exp(-tau[mask] / 0.011) * np.sin(2.0 * np.pi * f1 * tau[mask])
            wav[mask] += 0.25 * np.exp(-tau[mask] / 0.015) * np.sin(2.0 * np.pi * 1200.0 * tau[mask])
        else:
            # Clutter/hand/speech pop: low frequency
            f1 = rng.uniform(350.0, 1400.0)
            wav[mask] += 0.45 * np.exp(-tau[mask] / 0.025) * np.sin(2.0 * np.pi * f1 * tau[mask])

        wav_f = wav.astype(np.float32)
        if degraded:
            wav_f = augment_audio_degradation(wav_f, sr, rng, snr_white_db=10.0, snr_speech_db=0.0, reverb_dist_m=8.0)
        mel = extract_mel_patch(wav_f, sr, center_sec=0.10, window_ms=80.0, n_mels=64)
        mels.append(mel)
        labels.append(cls)
    return np.stack(mels, axis=0), np.asarray(labels, dtype=np.int64)


def run_exp_c_audio_benchmark() -> dict:
    """Exp C: NB24 training with degradations + CPU latency + synced vs +-100ms desync mute test."""
    torch.manual_seed(7)
    np.random.seed(7)
    x_tr, y_tr = _gen_acoustic_dataset(270, degraded=True, seed=101)
    x_va_clean, y_va_clean = _gen_acoustic_dataset(120, degraded=False, seed=202)
    x_va_deg, y_va_deg = _gen_acoustic_dataset(120, degraded=True, seed=303)

    model = AcousticContactCNN(num_classes=3)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()

    tx = torch.from_numpy(x_tr)
    ty = torch.from_numpy(y_tr)
    t_train0 = time.perf_counter()
    model.train()
    for _ in range(28):
        perm = torch.randperm(len(tx))
        for start in range(0, len(tx), 32):
            idx = perm[start:start + 32]
            loss = ce(model(tx[idx]), ty[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    train_sec = time.perf_counter() - t_train0

    model.eval()
    with torch.inference_mode():
        t_inf0 = time.perf_counter()
        logits_clean = model(torch.from_numpy(x_va_clean))
        inf_ms_batch = (time.perf_counter() - t_inf0) * 1000.0
        logits_deg = model(torch.from_numpy(x_va_deg))

    pred_clean = torch.argmax(logits_clean, dim=-1).numpy()
    pred_deg = torch.argmax(logits_deg, dim=-1).numpy()
    prob_deg = torch.softmax(logits_deg, dim=-1).numpy()[:, 0]
    y_deg_bin = (y_va_deg == 0).astype(int)

    # Sync/Desync gate stress check across shifts
    sr = 44100
    ev_times = [0.5, 1.2, 1.9, 2.6]
    dur = 3.2
    t = np.arange(int(dur * sr), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(9)
    ver = AudioVerifier(max_offset_ms=50.0, match_window_ms=20.0)

    def make_clip(shift_ms: float, noisy: bool = False):
        w = rng.normal(0.0, 0.004, size=t.size) + 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        for es in ev_times:
            i0 = int(round((es + shift_ms * 0.001) * sr))
            il = int(0.025 * sr)
            if 0 <= i0 < t.size - il:
                tau = np.arange(il, dtype=np.float64) / float(sr)
                w[i0:i0 + il] += 0.70 * np.exp(-tau / 0.004) * np.sin(2.0 * np.pi * 13500.0 * tau)
        wf = w.astype(np.float32)
        return augment_audio_degradation(wf, sr, rng, snr_white_db=10.0, snr_speech_db=0.0, reverb_dist_m=8.0) if noisy else wf

    sync_results = {}
    for tag, shift, degraded in [
        ("sync_0ms_clean", 0.0, False),
        ("sync_plus15ms_clean", 15.0, False),
        ("sync_minus15ms_degraded", -15.0, True),
        ("desync_plus100ms", 100.0, False),
        ("desync_minus100ms", -100.0, False),
    ]:
        rep, sc = ver.verify_candidates(ev_times, (make_clip(shift, degraded), sr))
        sync_results[tag] = {
            "is_muted": rep.is_muted,
            "reason": rep.reason,
            "offset_ms": round(rep.offset_ms, 2),
            "sync_snr": round(rep.sync_snr, 2),
            "zero_delta_all": all(s.score_delta == 0.0 for s in sc),
            "mean_delta": round(float(np.mean([s.score_delta for s in sc])), 4),
        }

    return {
        "train_sec_cpu": round(train_sec, 3),
        "cpu_ms_per_120_patches": round(inf_ms_batch, 2),
        "cpu_ms_per_patch": round(inf_ms_batch / len(x_va_clean), 4),
        "clean_3cls_acc": round(float(accuracy_score(y_va_clean, pred_clean)), 4),
        "degraded_3cls_acc": round(float(accuracy_score(y_va_deg, pred_deg)), 4),
        "degraded_bounce_auc": round(float(roc_auc_score(y_deg_bin, prob_deg)), 4),
        "sync_gate_matrix": sync_results,
    }


def write_outputs(report: dict) -> None:
    out_dir = ROOT / "eval_cv" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_p1_multimodal.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    exp_a = report["exp_a_real_154_player_context"]
    exp_b = report["exp_b_gpu_shadow_channel_ablation"]
    exp_c = report["exp_c_audio_dual_modal"]

    lines = [
        "# P1 Multimodal Ablation Report (`NB07-NB09`, `NB19`, `NB21-NB24`)",
        "",
        "## Exp A: Real `pp_train_data` 154 Videos (`NB07/NB08/NB21/NB22/NB23`, 5-Fold GroupKFold OOF)",
        "",
        f"- **Videos / Frames**: `{exp_a['n_videos']}` videos (`{exp_a['doubles_videos']}` doubles), `{exp_a['total_frames']}` frames",
        f"- **3-Frame Stride Interpolation**: `{exp_a['total_interpolated_player_boxes']}` track-frame boxes (`{exp_a['ms_per_video']} ms/video`, `{exp_a['court_side_switches']}` court-side switches)",
        f"- **Handedness profiles locked**: `{exp_a['profiles_locked']}` (`{exp_a['left_handed_estimated']}` left-dominant estimated)",
        f"- **Kinematic Kinks Mined (zero leakage)**: `{exp_a['kinks_total']}` (`{exp_a['kinks_in_table']}` in-table downward-upward vs `{exp_a['kinks_outside_table']}` outside-table)",
        f"- **5-Fold GroupKFold OOF AUC (11 player-context features)**: **`{exp_a['oof_player_context_auc']}`** (F1=`{exp_a['oof_player_context_f1']}`)",
        f"- **Mean `NB23` Wrist Repulsion `S`**: in-table=`{exp_a['mean_wrist_repulsion_in_table']}` vs outside-table=`{exp_a['mean_wrist_repulsion_outside_table']}`",
        "",
        "| Single Feature | OOF \\|ROC-AUC\\| |",
        "|---|---:|",
    ]
    for k, v in sorted(exp_a["single_feature_abs_aucs"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend([
        "",
        "## Exp B: GPU Controlled Ablation of `NB09` Shadow Convergence Channel in `NB19` `ContactPatchVerifier`",
        "",
        "| Variant | Device | Val ROC-AUC | Val F1 | Val Latency (ms/cand) |",
        "|---|---|---:|---:|---:|",
    ])
    for name, st in exp_b.items():
        lines.append(f"| `{name}` | `{st['device']}` | `{st['val_auc']}` | `{st['val_f1']}` | `{st['ms_per_candidate']}` |")

    lines.extend([
        "",
        "## Exp C: `NB24` 10 kHz Butterworth + 64-Mel `AcousticContactCNN` + Desync Mute Stress",
        "",
        f"- **CPU Inference**: `{exp_c['cpu_ms_per_patch']} ms / patch` (`{exp_c['cpu_ms_per_120_patches']} ms / 120 patches`)",
        f"- **3-Class Acc (Clean / Degraded 10dB+0dB+8m)**: `{exp_c['clean_3cls_acc']}` / `{exp_c['degraded_3cls_acc']}` (Degraded Bounce AUC=`{exp_c['degraded_bounce_auc']}`)",
        "",
        "| Sync Scenario | Muted | Reason | Est Offset (ms) | Mean Delta |",
        "|---|---|---|---:|---:|",
    ])
    for tag, sr_st in exp_c["sync_gate_matrix"].items():
        lines.append(f"| `{tag}` | `{sr_st['is_muted']}` | `{sr_st['reason']}` | `{sr_st['offset_ms']}` | `{sr_st['mean_delta']}` |")

    (out_dir / "ablation_p1_multimodal.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("[Ablation] Running Exp A: Real 154-video pp_train_data Player Context (NB07/08/21/22/23)...")
    exp_a = run_exp_a_real_154_player_context()
    print(f"  -> OOF AUC={exp_a['oof_player_context_auc']} F1={exp_a['oof_player_context_f1']} ({exp_a['ms_per_video']} ms/video)")

    print("[Ablation] Running Exp B: GPU Shadow Channel (NB09) inside ContactPatchVerifier (NB19)...")
    exp_b = run_shadow_channel_ablation(n_samples=480, epochs=8)
    print(f"  -> without_ch6={exp_b['without_shadow_ch6']['val_auc']} vs with_ch6={exp_b['with_shadow_ch6']['val_auc']}")

    print("[Ablation] Running Exp C: Acoustic 10kHz + 64-Mel CNN + Desync Fuse Stress (NB24)...")
    exp_c = run_exp_c_audio_benchmark()
    print(f"  -> deg_bounce_auc={exp_c['degraded_bounce_auc']}, cpu_ms/patch={exp_c['cpu_ms_per_patch']}")

    report = {
        "exp_a_real_154_player_context": exp_a,
        "exp_b_gpu_shadow_channel_ablation": exp_b,
        "exp_c_audio_dual_modal": exp_c,
    }
    write_outputs(report)
    print(f"[Ablation] Wrote {ROOT / 'eval_cv' / 'outputs' / 'ablation_p1_multimodal.md'}")


if __name__ == "__main__":
    main()
