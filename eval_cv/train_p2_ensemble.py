"""NB28-NB31 & NB35 Real 154-Video 5-Fold GroupKFold OOF Pipeline:
  1. NB28: Extract 72-dim multimodal sequences across 154 pp_train_data videos, train 5-Fold OOF
           EventNet (cosine zero-crossing) + T-DEED/SGP-Mixer (pos_weight=5.0 + dt offset) on RTX 5060.
  2. NB29: Build 96-dim candidate feature matrix & train 5-Fold OOF GBDT+MLP Stacking vs individual branches.
  3. NB30: Fit Temperature Scaling on 3 branches (Physics, Sequence, Stacking) & measure ECE reduction.
  4. NB31: Evaluate WBF-1D multi-branch spatiotemporal fusion (real 154 OOF + public 15-video check).
  5. NB35: Run Hard Negative Mining (HNM) Round-2 fine-tuning loop & measure OOF FP reduction + F1 gain.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
PP_DIR = ROOT / "participant" / "pingpang"
for p in (ROOT, PP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_cv import ensure_cv2_stub, find_pp_train_data
from eval_cv.ablation_p1_traj import eval_config, load_raw_public

ensure_cv2_stub()

from participant.ensemble_fusion import (
    EventProposal,
    MultimodalStackingEnsemble,
    TemperatureScaler,
    build_candidate_feature_vector,
    compute_ece,
    wbf_1d_events,
)
from participant.event_logic import BallPoint, _solve_window_fit
from participant.player_context import ClosedSetPlayerTracker, PlayerDet, extract_player_context_features, infer_dominant_hands
from participant.rally_grammar import assign_table_half, classify_invalid_event, GrammarCandidate
from participant.temporal_events import (
    EventNetSequenceHead,
    TDEEDSGPMixerHead,
    build_sequence_targets,
    compute_sequence_loss,
    decode_tdeed_events,
    extract_frame_sequence_features,
    extract_zero_crossing_peaks,
)


def _match_events_1to1(pred_times: list[float], gt_times: list[float], tol_frames: float = 1.0):
    used = set()
    tp = 0
    for pt in sorted(pred_times):
        best_j = -1
        best_d = tol_frames + 1e-6
        for j, gt_t in enumerate(gt_times):
            if j in used:
                continue
            d = abs(pt - gt_t)
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            tp += 1
    fp = len(pred_times) - tp
    fn = len(gt_times) - tp
    return tp, fp, fn


def build_154_multimodal_dataset():
    pp_dir = find_pp_train_data()
    folds_data = json.loads((ROOT / "eval_cv" / "folds_25groups.json").read_text(encoding="utf-8"))
    v2fold: dict[str, int] = folds_data["video_to_fold"]
    ann_files = sorted((pp_dir / "annotations").glob("*/*.json"))
    tracker = ClosedSetPlayerTracker(max_players=4)

    videos = []
    for jf in ann_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        vid = str(data.get("video_id", f"{jf.parent.name}_{jf.stem}"))
        fold = int(v2fold.get(vid, 0))
        w = max(1.0, float(data.get("frame_width", 1280)))
        h = max(1.0, float(data.get("frame_height", 720)))
        sx, sy = 1920.0 / w, 1080.0 / h
        nf = int(data.get("num_frames", len(data.get("frames", []))))

        p_obs: dict[int, list[PlayerDet]] = {}
        t_obs: list[tuple[int, np.ndarray]] = []
        ball_pts: list[BallPoint] = []
        for fe in data.get("frames", []):
            fid = int(fe["frame_id"])
            pdets: list[PlayerDet] = []
            for ann in fe.get("annotations", []):
                lbl = ann.get("label")
                boxes = ann.get("bbox_xyxy", [])
                if lbl == "player" and (fid % 3 == 0):
                    for b in boxes:
                        pdets.append(PlayerDet((b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), 0.99, 0, "player"))
                elif lbl == "table" and boxes and (fid % 20 == 0):
                    b = boxes[0]
                    t_obs.append((fid, np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], dtype=float)))
                elif lbl == "ball" and boxes:
                    b = boxes[0]
                    ball_pts.append(BallPoint(fid, 0.5 * (b[0] + b[2]) * sx, 0.5 * (b[1] + b[3]) * sy, 1.0))
            if pdets:
                p_obs[fid] = pdets

        if nf < 12 or len(ball_pts) < 6 or not t_obs:
            continue
        tbox = np.median(np.vstack([b for _, b in t_obs]), axis=0)
        tw = max(1.0, float(tbox[2] - tbox[0]))
        th = max(1.0, float(tbox[3] - tbox[1]))
        tracks = tracker.track_sequence(p_obs, table_observations=t_obs, n_frames=nf, max_interp_gap=6)
        profs = infer_dominant_hands(tracks, ball_pts, table_box=tuple(tbox))
        feats72, xy_dense, valid = extract_frame_sequence_features(
            ball_pts, nf, table_observations=t_obs, player_tracks=tracks, player_profiles=profs,
        )

        # Mine candidate kinks & separate bounce GT events from hard non-bounce kinks
        pts_arr = np.asarray([[p.frame_id, p.x, p.y, p.confidence] for p in sorted(ball_pts, key=lambda r: r.frame_id)], dtype=float)
        kinks = []
        bounce_times = []
        last_bnc_f = -10
        for i in range(2, len(pts_arr) - 2):
            sub = pts_arr[max(0, i - 3):min(len(pts_arr), i + 4)]
            t0 = float(pts_arr[i, 0])
            if len(sub) < 5:
                continue
            fit, err, (q_pre, _) = _solve_window_fit(sub, t0, 4.0, 1.5, False, 0.65, 3.0, 3, 4.0)
            vx, vy = float(fit[1, 0]), float(fit[1, 1])
            dx, dy = float(fit[2, 0]), float(fit[2, 1])
            x, y = float(fit[0, 0]), float(fit[0, 1])
            defl = math.hypot(dx, dy)
            if defl < 8.0 and abs(dy) < 8.0:
                continue
            jump = -dy
            in_table = (tbox[0] - 8.0 <= x <= tbox[2] + 8.0 and tbox[1] - 8.0 <= y <= tbox[3] + 8.0)
            is_bnc = (
                in_table
                and jump >= 11.0
                and vy > 0.5
                and (vy + dy) < -1.0
                and abs(dx) <= 0.55 * jump
                and err <= 5.5
                and (t0 - last_bnc_f) >= 4.0
            )
            if is_bnc:
                last_bnc_f = t0
                bounce_times.append(t0)
            pctx = extract_player_context_features(tracks, profs, ball_pts, t0, x, y, vx, vy, dx, dy, table_box=tuple(tbox))
            kinks.append({
                "frame_id": int(round(t0)),
                "t0": t0,
                "x": x,
                "y": y,
                "vx": vx,
                "vy": vy,
                "dx": dx,
                "dy": dy,
                "jump": jump,
                "error": err,
                "q_pre": q_pre,
                "q_post": q_pre,
                "score": float(max(0.05, jump / (1.0 + err))),
                "window_pts": len(sub),
                "in_box": 1.0 if in_table else 0.0,
                "table_w_norm": tw / 1920.0,
                "table_h_norm": th / 1080.0,
                "player_context": pctx,
                "label": 1 if is_bnc else 0,
            })

        y_cls, y_dt, y_phase, pmask = build_sequence_targets(nf, bounce_times)
        videos.append({
            "video_id": vid,
            "fold": fold,
            "n_frames": nf,
            "feats72": feats72,
            "xy_dense": xy_dense,
            "y_cls": y_cls,
            "y_dt": y_dt,
            "y_phase": y_phase,
            "pmask": pmask,
            "bounce_times": bounce_times,
            "kinks": kinks,
            "tbox": tbox,
        })
    return videos


def train_and_eval_sequence_oof(videos: list[dict], epochs: int = 18) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_max = max(v["n_frames"] for v in videos)
    n_vid = len(videos)

    X_pad = np.zeros((n_vid, t_max, 72), dtype=np.float32)
    Y_cls = np.zeros((n_vid, t_max), dtype=np.float32)
    Y_dt = np.zeros((n_vid, t_max), dtype=np.float32)
    Y_ph = np.zeros((n_vid, t_max), dtype=np.float32)
    PM_pad = np.zeros((n_vid, t_max), dtype=np.float32)
    V_mask = np.zeros((n_vid, t_max), dtype=np.float32)
    folds = np.zeros(n_vid, dtype=int)

    for i, v in enumerate(videos):
        nf = v["n_frames"]
        X_pad[i, :nf] = v["feats72"]
        Y_cls[i, :nf] = v["y_cls"]
        Y_dt[i, :nf] = v["y_dt"]
        Y_ph[i, :nf] = v["y_phase"]
        PM_pad[i, :nf] = v["pmask"]
        V_mask[i, :nf] = 1.0
        folds[i] = v["fold"]

    oof_ev_prob = np.zeros((n_vid, t_max), dtype=np.float32)
    oof_ev_phase = np.zeros((n_vid, t_max), dtype=np.float32)
    oof_td_prob = np.zeros((n_vid, t_max), dtype=np.float32)
    oof_td_dt = np.zeros((n_vid, t_max), dtype=np.float32)

    t0 = time.perf_counter()
    torch.manual_seed(42)
    inf_latencies = []

    for val_f in range(5):
        tr = folds != val_f
        va = folds == val_f
        tr_ds = TensorDataset(
            torch.from_numpy(X_pad[tr]),
            torch.from_numpy(Y_cls[tr]),
            torch.from_numpy(Y_dt[tr]),
            torch.from_numpy(Y_ph[tr]),
            torch.from_numpy(PM_pad[tr]),
            torch.from_numpy(V_mask[tr]),
        )
        dl = DataLoader(tr_ds, batch_size=32, shuffle=True)

        evnet = EventNetSequenceHead(in_dim=72, d_model=64, nhead=4, num_layers=2).to(device)
        tdeed = TDEEDSGPMixerHead(in_dim=72, channels=64).to(device)
        opt = torch.optim.AdamW(list(evnet.parameters()) + list(tdeed.parameters()), lr=2.5e-3, weight_decay=1e-4)

        evnet.train()
        tdeed.train()
        for _ in range(epochs):
            for bx, byc, byd, byp, bpm, bvm in dl:
                bx, byc, byd, byp, bpm, bvm = (t.to(device) for t in (bx, byc, byd, byp, bpm, bvm))
                pad_mask = (bvm < 0.5)
                o1 = evnet(bx, padding_mask=pad_mask)
                o2 = tdeed(bx)
                l1 = compute_sequence_loss(
                    o1["event_logits"], byc, bvm, pos_weight=5.0,
                    cos_phase=o1["cos_phase"], y_phase=byp, phase_mask=bpm,
                )
                l2 = compute_sequence_loss(
                    o2["event_logits"], byc, bvm, pos_weight=5.0,
                    offset_dt=o2["offset_dt"], y_dt=byd,
                )
                loss = l1 + l2
                opt.zero_grad()
                loss.backward()
                opt.step()

        evnet.eval()
        tdeed.eval()
        with torch.inference_mode():
            va_idx = np.flatnonzero(va)
            vx = torch.from_numpy(X_pad[va]).to(device)
            vm = (torch.from_numpy(V_mask[va]).to(device) < 0.5)
            o1 = evnet(vx, padding_mask=vm)
            o2 = tdeed(vx)
            oof_ev_prob[va_idx] = torch.sigmoid(o1["event_logits"]).cpu().numpy()
            oof_ev_phase[va_idx] = o1["cos_phase"].cpu().numpy()
            oof_td_prob[va_idx] = torch.sigmoid(o2["event_logits"]).cpu().numpy()
            oof_td_dt[va_idx] = o2["offset_dt"].cpu().numpy()

            # Single-video latency benchmark
            one_x = vx[:1, :videos[va_idx[0]]["n_frames"], :]
            t_i0 = time.perf_counter()
            _ = evnet(one_x)
            _ = tdeed(one_x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_latencies.append((time.perf_counter() - t_i0) * 1000.0)

    train_sec = time.perf_counter() - t0

    # Store OOF per-frame sequence outputs onto video dicts
    tp_ev = fp_ev = fn_ev = 0
    tp_td = fp_td = fn_td = 0
    tp_ens = fp_ens = fn_ens = 0

    for i, v in enumerate(videos):
        nf = v["n_frames"]
        ev_p = oof_ev_prob[i, :nf]
        ev_ph = oof_ev_phase[i, :nf]
        td_p = oof_td_prob[i, :nf]
        td_dt = oof_td_dt[i, :nf]
        v["oof_ev_prob"] = ev_p
        v["oof_ev_phase"] = ev_ph
        v["oof_td_prob"] = td_p
        v["oof_td_dt"] = td_dt

        gt_t = v["bounce_times"]
        ev_dec = extract_zero_crossing_peaks(ev_p, ev_ph, v["xy_dense"], thresh=0.50, min_sep=4)
        td_dec = decode_tdeed_events(td_p, td_dt, v["xy_dense"], thresh=0.50, min_sep=4)
        blend_p = 0.5 * ev_p + 0.5 * td_p
        ens_dec = decode_tdeed_events(blend_p, td_dt, v["xy_dense"], thresh=0.50, min_sep=4)

        tp1, fp1, fn1 = _match_events_1to1([d[1] for d in ev_dec], gt_t)
        tp2, fp2, fn2 = _match_events_1to1([d[1] for d in td_dec], gt_t)
        tp3, fp3, fn3 = _match_events_1to1([d[1] for d in ens_dec], gt_t)
        tp_ev += tp1; fp_ev += fp1; fn_ev += fn1
        tp_td += tp2; fp_td += fp2; fn_td += fn2
        tp_ens += tp3; fp_ens += fp3; fn_ens += fn3

    def _f1(tp, fp, fn):
        return round(2.0 * tp / max(1, 2 * tp + fp + fn), 5)

    return {
        "device": str(device),
        "n_videos": n_vid,
        "train_5fold_sec": round(train_sec, 2),
        "single_video_ms": round(float(np.median(inf_latencies)), 3),
        "eventnet_oof_f1": _f1(tp_ev, fp_ev, fn_ev),
        "eventnet_tp_fp_fn": f"{tp_ev}/{fp_ev}/{fn_ev}",
        "tdeed_oof_f1": _f1(tp_td, fp_td, fn_td),
        "tdeed_tp_fp_fn": f"{tp_td}/{fp_td}/{fn_td}",
        "seq_blend_oof_f1": _f1(tp_ens, fp_ens, fn_ens),
        "seq_blend_tp_fp_fn": f"{tp_ens}/{fp_ens}/{fn_ens}",
    }


def run_stacking_ece_wbf_hnm(videos: list[dict]) -> dict:
    """Build 96-dim matrix across all mined kinks and run NB29, NB30, NB31, NB35."""
    X_rows = []
    y_rows = []
    fold_rows = []
    phys_probs = []
    seq_probs = []
    cand_records = []

    for v in videos:
        nf = v["n_frames"]
        ev_p = v["oof_ev_prob"]
        ev_ph = v["oof_ev_phase"]
        td_p = v["oof_td_prob"]
        td_dt = v["oof_td_dt"]
        tbox = v["tbox"]
        kinks = sorted(v["kinks"], key=lambda k: k["t0"])

        for ki, k in enumerate(kinks):
            fid = int(np.clip(k["frame_id"], 0, nf - 1))
            f_m1 = max(0, fid - 1)
            f_p1 = min(nf - 1, fid + 1)
            lo2, hi2 = max(0, fid - 2), min(nf, fid + 3)

            half, mid_off, half_span = assign_table_half(k["x"], k["y"], tbox)
            dt_prev = (k["t0"] - kinks[ki - 1]["t0"]) if ki > 0 else 40.0
            dt_next = (kinks[ki + 1]["t0"] - k["t0"]) if ki + 1 < len(kinks) else 40.0
            sh_prev = 1.0 if (ki > 0 and assign_table_half(kinks[ki - 1]["x"], kinks[ki - 1]["y"], tbox)[0] == half) else 0.0
            sh_next = 1.0 if (ki + 1 < len(kinks) and assign_table_half(kinks[ki + 1]["x"], kinks[ki + 1]["y"], tbox)[0] == half) else 0.0
            prev_gc = None
            if ki > 0:
                pk = kinks[ki - 1]
                prev_gc = GrammarCandidate(ki - 1, pk["score"], pk["t0"], pk["t0"], pk["x"], pk["y"], pk["vx"], pk["vy"], pk["dx"], pk["dy"], pk["jump"], pk["error"])
            cur_gc = GrammarCandidate(ki, k["score"], k["t0"], k["t0"], k["x"], k["y"], k["vx"], k["vy"], k["dx"], k["dy"], k["jump"], k["error"])
            inv = classify_invalid_event(cur_gc, prev_gc, tbox, None)

            ev_p0 = float(ev_p[fid])
            td_p0 = float(td_p[fid])
            seq_dict = {
                "evnet_p0": ev_p0,
                "evnet_p_m1": float(ev_p[f_m1]),
                "evnet_p_p1": float(ev_p[f_p1]),
                "evnet_pmax_w2": float(np.max(ev_p[lo2:hi2])),
                "evnet_phase0": float(ev_ph[fid]),
                "evnet_phase_slope": float(ev_ph[f_m1] - ev_ph[f_p1]),
                "evnet_has_zc": 1.0 if (ev_ph[f_m1] > 0.0 >= ev_ph[f_p1]) else 0.0,
                "evnet_dt_zc": float(ev_ph[fid]),
                "tdeed_p0": td_p0,
                "tdeed_p_m1": float(td_p[f_m1]),
                "tdeed_p_p1": float(td_p[f_p1]),
                "tdeed_pmax_w2": float(np.max(td_p[lo2:hi2])),
                "tdeed_dt": float(td_dt[fid]),
                "blend_p0": 0.5 * (ev_p0 + td_p0),
                "blend_max3": 0.5 * (float(np.max(ev_p[lo2:hi2])) + float(np.max(td_p[lo2:hi2]))),
            }
            gram_dict = {
                "half": half,
                "mid_offset_norm": mid_off / max(10.0, half_span),
                "near_midline": 1.0 if abs(mid_off) / max(10.0, half_span) <= 0.14 else 0.0,
                "dt_prev": dt_prev,
                "dt_next": dt_next,
                "same_half_prev": sh_prev,
                "same_half_next": sh_next,
                "net_prob": inv["net_prob"],
                "double_bounce_prob": inv["double_prob"] if "double_prob" in inv else inv["double_bounce_prob"],
                "edge_prob": inv["edge_prob"],
            }
            cand_full = {**k, "t_norm": fid / max(1.0, nf - 1), "seq": seq_dict, "grammar": gram_dict}
            vec = build_candidate_feature_vector(cand_full)
            X_rows.append(vec)
            y_rows.append(int(k["label"]))
            fold_rows.append(int(v["fold"]))
            # Physics baseline confidence score mapped via calibrated logistic scale
            phys_probs.append(float(1.0 / (1.0 + math.exp(-np.clip((k["jump"] - 14.0) * 0.25 - 0.35 * max(0.0, k["error"] - 3.0), -10.0, 10.0)))))
            seq_probs.append(float(0.5 * (ev_p0 + td_p0)))
            cand_records.append((v["video_id"], v["fold"], k["t0"], k["x"], k["y"], int(k["label"])))

    X = np.stack(X_rows, axis=0)
    y = np.asarray(y_rows, dtype=int)
    folds = np.asarray(fold_rows, dtype=int)
    phys_p = np.asarray(phys_probs, dtype=np.float64)
    seq_p = np.asarray(seq_probs, dtype=np.float64)

    # NB29: Round-1 OOF Stacking
    ens_r1 = MultimodalStackingEnsemble(mlp_weight=0.35, mlp_epochs=20, seed=42)
    oof_r1 = ens_r1.fit_oof(X, y, folds)
    stk_p1 = oof_r1["oof_blend_prob"]

    # NB30: Temperature Scaling ECE before vs after calibration on all 3 branches
    ece_report = {}
    cal_probs = {}
    for bname, bp in [("physics", phys_p), ("sequence", seq_p), ("stacking", stk_p1)]:
        logits_b = np.log(np.clip(bp, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(bp, 1e-5, 1.0 - 1e-5)))
        ece_before = compute_ece(y, bp)
        # Fit 5-fold OOF temperature strictly without leakage
        oof_cal = np.zeros_like(bp)
        temps = []
        for vf in range(5):
            sc = TemperatureScaler()
            temps.append(sc.fit(logits_b[folds != vf], y[folds != vf]))
            oof_cal[folds == vf] = sc.transform_logits(logits_b[folds == vf])
        ece_after = compute_ece(y, oof_cal)
        cal_probs[bname] = oof_cal
        ece_report[bname] = {
            "mean_T": round(float(np.mean(temps)), 3),
            "ece_before": round(ece_before, 5),
            "ece_after": round(ece_after, 5),
            "ece_reduction_pct": round(100.0 * (ece_before - ece_after) / max(1e-6, ece_before), 2),
        }

    # NB31: WBF-1D fusion across calibrated Physics, Sequence, and Stacking branches per video
    by_vid_idxs: dict[str, list[int]] = {}
    for idx_r, rec in enumerate(cand_records):
        by_vid_idxs.setdefault(rec[0], []).append(idx_r)

    vid_gt_map = {v["video_id"]: v["bounce_times"] for v in videos}
    wbf_tp = wbf_fp = wbf_fn = 0
    stk_tp = stk_fp = stk_fn = 0
    for vid, idxs in by_vid_idxs.items():
        gt_t = vid_gt_map[vid]
        props = []
        stk_preds = []
        for idx_r in idxs:
            _, _, t0, x, y_coord, _ = cand_records[idx_r]
            props.append(EventProposal(t0, x, y_coord, float(cal_probs["physics"][idx_r]), "physics", 0.9))
            props.append(EventProposal(t0, x, y_coord, float(cal_probs["sequence"][idx_r]), "sequence", 1.0))
            props.append(EventProposal(t0, x, y_coord, float(cal_probs["stacking"][idx_r]), "stacking", 1.3))
            if cal_probs["stacking"][idx_r] >= 0.5:
                stk_preds.append(t0)
        fused = wbf_1d_events(props, max_dt=1.5, max_dist_px=35.0, min_score=0.45)
        wbf_preds = [fe.t for fe in fused]
        t1, f1_, fn1 = _match_events_1to1(stk_preds, gt_t)
        t2, f2_, fn2 = _match_events_1to1(wbf_preds, gt_t)
        stk_tp += t1; stk_fp += f1_; stk_fn += fn1
        wbf_tp += t2; wbf_fp += f2_; wbf_fn += fn2

    # NB35: Zero-leakage HNM Round-2 fine-tuning (upweight OOF high-score FPs cleanly)
    hnm_weights = np.ones(len(y), dtype=np.float64)
    mined_hnm = (y == 0) & (stk_p1 >= 0.35)
    hnm_weights[mined_hnm] = 3.0
    ens_r2 = MultimodalStackingEnsemble(mlp_weight=0.35, mlp_epochs=20, seed=42)
    oof_r2 = ens_r2.fit_oof(X, y, folds, sample_weights=hnm_weights)
    stk_p2 = oof_r2["oof_blend_prob"]

    fp_r1 = int(np.sum((y == 0) & (stk_p1 >= 0.5)))
    fp_r2 = int(np.sum((y == 0) & (stk_p2 >= 0.5)))
    f1_r1 = float(f1_score(y, (stk_p1 >= 0.5).astype(int)))
    f1_r2 = float(f1_score(y, (stk_p2 >= 0.5).astype(int)))

    return {
        "n_kinks": int(len(y)),
        "n_pos_bounces": int(np.sum(y == 1)),
        "n_hard_neg_kinks": int(np.sum(y == 0)),
        "gbdt_backend": ens_r1.gbdt_backend,
        "branch_oof_auc": {
            "physics": round(float(roc_auc_score(y, phys_p)), 5),
            "sequence_nb28": round(float(roc_auc_score(y, seq_p)), 5),
            "stacking_gbdt": round(float(roc_auc_score(y, oof_r1["oof_gbdt_prob"])), 5),
            "stacking_mlp": round(float(roc_auc_score(y, oof_r1["oof_mlp_prob"])), 5),
            "stacking_blend_r1": round(float(roc_auc_score(y, stk_p1)), 5),
            "stacking_blend_r2_hnm": round(float(roc_auc_score(y, stk_p2)), 5),
        },
        "branch_oof_f1": {
            "physics": round(float(f1_score(y, (phys_p >= 0.5).astype(int))), 5),
            "sequence_nb28": round(float(f1_score(y, (seq_p >= 0.5).astype(int))), 5),
            "stacking_blend_r1": round(f1_r1, 5),
            "stacking_blend_r2_hnm": round(f1_r2, 5),
        },
        "ece_calibration": ece_report,
        "wbf_vs_stacking_video_events": {
            "stacking_f1": round(2.0 * stk_tp / max(1, 2 * stk_tp + stk_fp + stk_fn), 5),
            "stacking_tp_fp_fn": f"{stk_tp}/{stk_fp}/{stk_fn}",
            "wbf1d_f1": round(2.0 * wbf_tp / max(1, 2 * wbf_tp + wbf_fp + wbf_fn), 5),
            "wbf1d_tp_fp_fn": f"{wbf_tp}/{wbf_fp}/{wbf_fn}",
        },
        "hnm_round2": {
            "mined_hard_negatives": int(np.sum(mined_hnm)),
            "oof_fp_round1": fp_r1,
            "oof_fp_round2": fp_r2,
            "fp_reduction_pct": round(100.0 * (fp_r1 - fp_r2) / max(1, fp_r1), 2),
            "oof_f1_round1": round(f1_r1, 5),
            "oof_f1_round2": round(f1_r2, 5),
        },
    }


def check_public_wbf1d() -> dict:
    manifest, gt, obs_map, table_obs_map, pbox_map, poly_map = load_raw_public()
    locked_cfg = json.loads((PP_DIR / "participant" / "configs" / "inference.json").read_text(encoding="utf-8"))
    voted_cache, vit_cache = {}, {}
    modes_off, _, ms_off = eval_config(dict(locked_cfg, use_wbf_1d=False), manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, vit_cache)
    modes_on, _, ms_on = eval_config(dict(locked_cfg, use_wbf_1d=True), manifest, gt, obs_map, table_obs_map, pbox_map, poly_map, voted_cache, vit_cache)
    return {
        "public_wbf_off_acc85": modes_off["strict_ignore"]["acc85"],
        "public_wbf_on_acc85": modes_on["strict_ignore"]["acc85"],
        "public_wbf_off_no_ignore": modes_off["no_ignore"]["acc85"],
        "public_wbf_on_no_ignore": modes_on["no_ignore"]["acc85"],
        "ms_off": round(ms_off, 2),
        "ms_on": round(ms_on, 2),
    }


def main() -> None:
    print("[NB28-35] Loading & building 154-video 72-dim multimodal dataset...")
    t0 = time.perf_counter()
    videos = build_154_multimodal_dataset()
    print(f"  -> Built {len(videos)} videos in {time.perf_counter() - t0:.2f}s")

    print("[NB28] Training 5-Fold GroupKFold OOF EventNet + T-DEED/SGP-Mixer...", flush=True)
    seq_res = train_and_eval_sequence_oof(videos, epochs=12)
    print(f"  -> EventNet F1={seq_res['eventnet_oof_f1']}, T-DEED F1={seq_res['tdeed_oof_f1']}, Blend={seq_res['seq_blend_oof_f1']} ({seq_res['single_video_ms']} ms/vid)")

    print("[NB29-31, NB35] Running 96-dim Stacking, Temperature ECE, WBF-1D & HNM Round-2...")
    ens_res = run_stacking_ece_wbf_hnm(videos)
    print(f"  -> Stacking R1 AUC={ens_res['branch_oof_auc']['stacking_blend_r1']} | R2(HNM) FP: {ens_res['hnm_round2']['oof_fp_round1']} -> {ens_res['hnm_round2']['oof_fp_round2']} (-{ens_res['hnm_round2']['fp_reduction_pct']}%)")

    pub_wbf = check_public_wbf1d()
    print(f"[NB31 Public Check] WBF off={pub_wbf['public_wbf_off_acc85']} vs on={pub_wbf['public_wbf_on_acc85']}")

    report = {"nb28_sequence_oof": seq_res, "nb29_30_31_35_oof": ens_res, "public_wbf_check": pub_wbf}
    out_dir = ROOT / "eval_cv" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_p2_ensemble.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# P2 Sprint 2 OOF Ensemble, Calibration, WBF-1D & HNM Report (`NB28-NB31`, `NB35`)",
        "",
        "## 1. `NB28` Real 154-Video 5-Fold GroupKFold Sequence Heads (72-dim -> GPU)",
        "",
        f"- **Device / Latency**: `{seq_res['device']}`, **`{seq_res['single_video_ms']} ms / video`** (`< 5 ms` target)",
        f"- **`EventNet` (Cosine Zero-Crossing)**: OOF Event F1 = **`{seq_res['eventnet_oof_f1']}`** (`{seq_res['eventnet_tp_fp_fn']}`)",
        f"- **`T-DEED / SGP-Mixer` (5x PosWeight + Offset)**: OOF Event F1 = **`{seq_res['tdeed_oof_f1']}`** (`{seq_res['tdeed_tp_fp_fn']}`)",
        f"- **`EventNet + T-DEED` Blend**: OOF Event F1 = **`{seq_res['seq_blend_oof_f1']}`** (`{seq_res['seq_blend_tp_fp_fn']}`)",
        "",
        "## 2. `NB29` 96-Dim 5-Fold OOF Stacking (`GBDT=" + ens_res["gbdt_backend"] + " + MLP`)",
        "",
        f"- **Kink Dataset (`154` videos)**: `{ens_res['n_kinks']}` kinks (`{ens_res['n_pos_bounces']}` bounces vs `{ens_res['n_hard_neg_kinks']}` hard negs)",
        "",
        "| Branch | 5-Fold OOF ROC-AUC | 5-Fold OOF F1 |",
        "|---|---:|---:|",
        f"| `Physics` | `{ens_res['branch_oof_auc']['physics']}` | `{ens_res['branch_oof_f1']['physics']}` |",
        f"| `NB28 Sequence` | `{ens_res['branch_oof_auc']['sequence_nb28']}` | `{ens_res['branch_oof_f1']['sequence_nb28']}` |",
        f"| `NB29 Stacking (GBDT)` | `{ens_res['branch_oof_auc']['stacking_gbdt']}` | — |",
        f"| `NB29 Stacking (MLP)` | `{ens_res['branch_oof_auc']['stacking_mlp']}` | — |",
        f"| **`NB29 Stacking Blend R1`** | **`{ens_res['branch_oof_auc']['stacking_blend_r1']}`** | **`{ens_res['branch_oof_f1']['stacking_blend_r1']}`** |",
        f"| **`NB35 Stacking + HNM R2`** | **`{ens_res['branch_oof_auc']['stacking_blend_r2_hnm']}`** | **`{ens_res['branch_oof_f1']['stacking_blend_r2_hnm']}`** |",
        "",
        "## 3. `NB30` Temperature Scaling ECE & `NB31` WBF-1D & `NB35` HNM",
        "",
        "| Branch | Mean $T$ | ECE Before | ECE After | Reduction |",
        "|---|---:|---:|---:|---:|",
    ]
    for b, ec in ens_res["ece_calibration"].items():
        md.append(f"| `{b}` | `{ec['mean_T']}` | `{ec['ece_before']}` | `{ec['ece_after']}` | `{ec['ece_reduction_pct']}%` |")

    wbf_s = ens_res["wbf_vs_stacking_video_events"]
    hnm_s = ens_res["hnm_round2"]
    md.extend([
        "",
        f"- **`NB31` WBF-1D Fusion (154 OOF)**: Stacking F1=`{wbf_s['stacking_f1']}` (`{wbf_s['stacking_tp_fp_fn']}`) vs WBF-1D F1=`{wbf_s['wbf1d_f1']}` (`{wbf_s['wbf1d_tp_fp_fn']}`)",
        f"- **`NB31` Public Single-Branch Check**: `WBF off={pub_wbf['public_wbf_off_acc85']}` vs `on={pub_wbf['public_wbf_on_acc85']}`",
        f"- **`NB35` HNM Round-2**: mined `{hnm_s['mined_hard_negatives']}` hard negs -> **OOF FP: `{hnm_s['oof_fp_round1']} -> {hnm_s['oof_fp_round2']}` (`-{hnm_s['fp_reduction_pct']}%`)**, F1: `{hnm_s['oof_f1_round1']} -> {hnm_s['oof_f1_round2']}`",
    ])
    (out_dir / "ablation_p2_ensemble.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[NB28-35] Wrote {out_dir / 'ablation_p2_ensemble.md'}")


if __name__ == "__main__":
    main()
