"""NB29/NB30/NB31: 96-dim multimodal GBDT+MLP Stacking, Temperature Scaling ECE calibration, and 1D WBF."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

STACKING_FEAT_DIM = 96

STACKING_FEATURE_NAMES: tuple[str, ...] = (
    # 0..27: 2D Ballistic Physics (28)
    "phys_vx", "phys_vy", "phys_dx", "phys_dy", "phys_jump", "phys_error",
    "phys_q_pre", "phys_q_post", "phys_score", "phys_speed_in", "phys_speed_out",
    "phys_vx_out", "phys_vy_out", "phys_vx_sign_flip", "phys_vy_down_to_up",
    "phys_lat_dx_ratio", "phys_abs_vy_in_ratio", "phys_gravity_est",
    "phys_window_pts", "phys_left_pts", "phys_right_pts",
    "phys_x_norm", "phys_y_norm", "phys_t_norm",
    "phys_poly_sd", "phys_in_box", "phys_table_w_norm", "phys_table_h_norm",
    # 28..41: Player Context (NB08/21/22/23) (14)
    "pc_wrist_repulsion", "pc_min_wrist_dist", "pc_wrist_swing_accel",
    "pc_min_toss_wrist_dist", "pc_racket_dist", "pc_approach_dot",
    "pc_racket_hit_prob", "pc_min_torso_dist", "pc_in_torso_bbox",
    "pc_torso_overlap_ratio", "pc_occlusion_passage",
    "pc_player_count", "pc_has_context", "pc_toss_guard_flag",
    # 42..55: Visual Patch (NB19) & Shadow (NB09) (14)
    "vis_bounce_prob", "vis_cls_bounce", "vis_cls_racket", "vis_cls_juggle",
    "vis_cls_toss", "vis_cls_net", "vis_cls_bg",
    "vis_dt", "vis_dx", "vis_dy",
    "vis_shadow_score", "vis_shadow_dist_t0", "vis_shadow_conv_ratio", "vis_has_patch",
    # 56..71: Sequence Heads EventNet + T-DEED (NB28) (16)
    "seq_evnet_p0", "seq_evnet_p_m1", "seq_evnet_p_p1", "seq_evnet_pmax_w2",
    "seq_evnet_phase0", "seq_evnet_phase_slope", "seq_evnet_has_zc", "seq_evnet_dt_zc",
    "seq_tdeed_p0", "seq_tdeed_p_m1", "seq_tdeed_p_p1", "seq_tdeed_pmax_w2",
    "seq_tdeed_dt", "seq_blend_p0", "seq_blend_max3", "seq_has_seq",
    # 72..77: Acoustic Dual-Modal (NB24) (6)
    "aud_muted", "aud_onset_z", "aud_bounce_prob", "aud_hit_prob", "aud_delta", "aud_has",
    # 78..87: Rally Grammar HMM & Invalid Classifier (NB32/NB34) (10)
    "gram_is_half_a", "gram_mid_offset_norm", "gram_near_midline",
    "gram_dt_prev", "gram_dt_next", "gram_same_half_prev", "gram_same_half_next",
    "gram_net_prob", "gram_double_prob", "gram_edge_prob",
    # 88..95: Optional 3D Track Hot-Plug Slots (8)
    "d3_z", "d3_vz_in", "d3_vz_out", "d3_dvz", "d3_dist_z0", "d3_cor_est", "d3_spin_proxy", "d3_valid",
)
assert len(STACKING_FEATURE_NAMES) == STACKING_FEAT_DIM


def build_candidate_feature_vector(cand: Mapping[str, Any]) -> np.ndarray:
    """Pack a candidate metadata dict into the fixed 96-dim float32 Stacking feature vector."""
    v = np.zeros(STACKING_FEAT_DIM, dtype=np.float32)
    vx = float(cand.get("vx", 0.0))
    vy = float(cand.get("vy", 0.0))
    dx = float(cand.get("dx", 0.0))
    dy = float(cand.get("dy", 0.0))
    jump = float(cand.get("jump", -dy))
    err = float(cand.get("error", 2.0))
    vx_out, vy_out = vx + dx, vy + dy
    spd_in = hypot(vx, vy)
    spd_out = hypot(vx_out, vy_out)

    # 0..27 Physics
    v[0:18] = [
        vx / 30.0, vy / 30.0, dx / 30.0, dy / 30.0, jump / 40.0, err / 6.0,
        float(cand.get("q_pre", 1.5)) / 5.0, float(cand.get("q_post", 1.5)) / 5.0,
        float(cand.get("score", jump / (1.0 + err))) / 15.0,
        spd_in / 40.0, spd_out / 40.0, vx_out / 30.0, vy_out / 30.0,
        1.0 if (vx * vx_out < 0.0) else 0.0,
        1.0 if (vy > 0.5 and vy_out < -0.5) else 0.0,
        abs(dx) / max(1.0, jump),
        abs(vy) / max(1.0, spd_in),
        float(cand.get("gravity", 1.5)) / 5.0,
    ]
    v[18:28] = [
        float(cand.get("window_pts", 6.0)) / 10.0,
        float(cand.get("left_pts", 3.0)) / 5.0,
        float(cand.get("right_pts", 3.0)) / 5.0,
        float(cand.get("x", 960.0)) / 1920.0,
        float(cand.get("y", 540.0)) / 1080.0,
        float(cand.get("t_norm", 0.5)),
        float(cand.get("poly_sd", 20.0)) / 100.0,
        float(cand.get("in_box", 1.0)),
        float(cand.get("table_w_norm", 0.35)),
        float(cand.get("table_h_norm", 0.25)),
    ]

    # 28..41 Player context
    pc = cand.get("player_context") or {}
    if pc:
        v[28:42] = [
            float(pc.get("wrist_repulsion_score", 0.0)),
            float(pc.get("min_wrist_norm_dist", 2.0)) / 3.0,
            float(pc.get("wrist_swing_accel_norm", 0.0)) / 3.0,
            float(pc.get("min_toss_wrist_norm_dist", 2.0)) / 3.0,
            float(pc.get("ball_to_racket_dist_norm", 2.0)) / 3.0,
            float(pc.get("approach_dot", 0.0)),
            float(pc.get("is_racket_hit_prob", 0.0)),
            float(pc.get("min_torso_norm_dist", 2.0)) / 3.0,
            float(pc.get("in_torso_bbox", 0.0)),
            float(pc.get("torso_overlap_ratio", 0.0)),
            float(pc.get("occlusion_passage_flag", 0.0)),
            float(pc.get("player_count", 2.0)) / 4.0,
            1.0,
            float(pc.get("toss_guard_flag", 0.0)),
        ]
    else:
        v[29] = 1.0
        v[31:33] = [1.0, 1.0]
        v[35] = 1.0

    # 42..55 Patch & shadow
    pv = cand.get("patch") or {}
    if pv:
        cp = pv.get("class_probs") or {}
        v[42:56] = [
            float(pv.get("bounce_prob", 0.5)),
            float(cp.get("bounce", pv.get("bounce_prob", 0.5))),
            float(cp.get("racket_hit", 0.0)),
            float(cp.get("juggle", 0.0)),
            float(cp.get("serve_toss", 0.0)),
            float(cp.get("net_edge", 0.0)),
            float(cp.get("background_valid_false", 0.0)),
            float(pv.get("dt", 0.0)),
            float(pv.get("dx", 0.0)) / 10.0,
            float(pv.get("dy", 0.0)) / 10.0,
            float(pv.get("shadow_score", 0.0)),
            float(pv.get("shadow_dist_t0", 10.0)) / 40.0,
            float(pv.get("shadow_conv_ratio", 1.0)) / 4.0,
            1.0,
        ]

    # 56..71 Sequence heads
    sq = cand.get("seq") or {}
    if sq:
        v[56:72] = [
            float(sq.get("evnet_p0", 0.0)),
            float(sq.get("evnet_p_m1", 0.0)),
            float(sq.get("evnet_p_p1", 0.0)),
            float(sq.get("evnet_pmax_w2", 0.0)),
            float(sq.get("evnet_phase0", 0.0)),
            float(sq.get("evnet_phase_slope", 0.0)),
            float(sq.get("evnet_has_zc", 0.0)),
            float(sq.get("evnet_dt_zc", 0.0)),
            float(sq.get("tdeed_p0", 0.0)),
            float(sq.get("tdeed_p_m1", 0.0)),
            float(sq.get("tdeed_p_p1", 0.0)),
            float(sq.get("tdeed_pmax_w2", 0.0)),
            float(sq.get("tdeed_dt", 0.0)),
            float(sq.get("blend_p0", 0.0)),
            float(sq.get("blend_max3", 0.0)),
            1.0,
        ]

    # 72..77 Audio
    au = cand.get("audio") or {}
    if au:
        v[72:78] = [
            1.0 if au.get("muted", True) else 0.0,
            float(au.get("peak_onset_z", 0.0)) / 10.0,
            float(au.get("bounce_prob", 0.0)),
            float(au.get("hit_prob", 0.0)),
            float(au.get("score_delta", 0.0)) / 3.0,
            1.0,
        ]
    else:
        v[72] = 1.0

    # 78..87 Grammar HMM
    gr = cand.get("grammar") or {}
    if gr:
        v[78:88] = [
            1.0 if gr.get("half", "A") == "A" else -1.0,
            float(gr.get("mid_offset_norm", 0.0)),
            float(gr.get("near_midline", 0.0)),
            min(60.0, float(gr.get("dt_prev", 30.0))) / 30.0,
            min(60.0, float(gr.get("dt_next", 30.0))) / 30.0,
            float(gr.get("same_half_prev", 0.0)),
            float(gr.get("same_half_next", 0.0)),
            float(gr.get("net_prob", 0.0)),
            float(gr.get("double_bounce_prob", 0.0)),
            float(gr.get("edge_prob", 0.0)),
        ]

    # 88..95 Optional 3D slots
    d3 = cand.get("d3") or {}
    if d3:
        v[88:96] = [
            float(d3.get("z", 0.0)),
            float(d3.get("vz_in", 0.0)),
            float(d3.get("vz_out", 0.0)),
            float(d3.get("dvz", 0.0)),
            float(d3.get("dist_z0", 0.0)),
            float(d3.get("cor_est", 0.0)),
            float(d3.get("spin_proxy", 0.0)),
            1.0,
        ]

    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class StackingMLP(nn.Module):
    """Lightweight regularized MLP paired with GBDT in NB29 Stacking."""

    def __init__(self, in_dim: int = STACKING_FEAT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _create_gbdt(seed: int = 42):
    try:
        from catboost import CatBoostClassifier  # type: ignore
        return CatBoostClassifier(
            iterations=220, depth=5, learning_rate=0.06, random_seed=seed, verbose=False,
        ), "catboost"
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier  # type: ignore
        return LGBMClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.06, random_state=seed, verbose=-1,
        ), "lightgbm"
    except ImportError:
        pass
    return HistGradientBoostingClassifier(
        max_iter=180, max_depth=5, learning_rate=0.06, l2_regularization=1.0, random_state=seed,
    ), "hist_gbdt"


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


class MultimodalStackingEnsemble:
    """NB29: Zero-leakage 5-Fold OOF GBDT + MLP Stacking meta-learner."""

    def __init__(self, mlp_weight: float = 0.35, mlp_epochs: int = 35, seed: int = 42):
        self.mlp_weight = float(mlp_weight)
        self.mlp_epochs = int(mlp_epochs)
        self.seed = int(seed)
        self.gbdt_backend = "hist_gbdt"
        self.fold_models: dict[int, tuple[Any, StackingMLP, StandardScaler]] = {}

    def _fit_one_fold(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        w_tr: np.ndarray | None,
        fold_seed: int,
    ) -> tuple[Any, StackingMLP, StandardScaler]:
        gbdt, backend = _create_gbdt(seed=fold_seed)
        self.gbdt_backend = backend
        if w_tr is not None:
            gbdt.fit(x_tr, y_tr, sample_weight=w_tr)
        else:
            gbdt.fit(x_tr, y_tr)

        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr).astype(np.float32)

        torch.manual_seed(fold_seed)
        mlp = StackingMLP(in_dim=x_tr.shape[1])
        opt = torch.optim.AdamW(mlp.parameters(), lr=2.5e-3, weight_decay=2e-4)
        xt = torch.from_numpy(x_tr_s)
        yt = torch.from_numpy(y_tr.astype(np.float32))
        wt = torch.from_numpy((w_tr if w_tr is not None else np.ones(len(y_tr))).astype(np.float32))

        pos_ratio = float(np.sum(y_tr == 0)) / max(1.0, float(np.sum(y_tr == 1)))
        pw = torch.tensor([min(8.0, pos_ratio)], dtype=torch.float32)

        mlp.train()
        for _ in range(self.mlp_epochs):
            logits = mlp(xt)
            loss_raw = nn.functional.binary_cross_entropy_with_logits(logits, yt, pos_weight=pw, reduction="none")
            loss = (loss_raw * wt).sum() / (wt.sum() + 1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
        mlp.eval()
        return gbdt, mlp, scaler

    def fit_oof(
        self,
        X: np.ndarray,
        y: np.ndarray,
        folds: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)
        folds_arr = np.asarray(folds, dtype=int)
        uniq_folds = sorted(int(f) for f in np.unique(folds_arr))

        oof_gbdt = np.zeros(len(y_arr), dtype=np.float64)
        oof_mlp = np.zeros(len(y_arr), dtype=np.float64)
        self.fold_models.clear()

        for val_f in uniq_folds:
            tr = folds_arr != val_f
            va = folds_arr == val_f
            w_tr = sample_weights[tr] if sample_weights is not None else None
            gbdt, mlp, scaler = self._fit_one_fold(X_arr[tr], y_arr[tr], w_tr, self.seed + val_f)
            self.fold_models[val_f] = (gbdt, mlp, scaler)

            oof_gbdt[va] = gbdt.predict_proba(X_arr[va])[:, 1]
            with torch.inference_mode():
                va_s = scaler.transform(X_arr[va]).astype(np.float32)
                oof_mlp[va] = torch.sigmoid(mlp(torch.from_numpy(va_s))).numpy()

        oof_blend = (1.0 - self.mlp_weight) * oof_gbdt + self.mlp_weight * oof_mlp
        return {
            "oof_gbdt_prob": oof_gbdt,
            "oof_mlp_prob": oof_mlp,
            "oof_blend_prob": oof_blend,
            "oof_blend_logit": _prob_to_logit(oof_blend),
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.fold_models:
            raise RuntimeError("MultimodalStackingEnsemble has not been fitted yet.")
        X_arr = np.asarray(X, dtype=np.float32)
        probs = np.zeros(len(X_arr), dtype=np.float64)
        for gbdt, mlp, scaler in self.fold_models.values():
            pg = gbdt.predict_proba(X_arr)[:, 1]
            with torch.inference_mode():
                xs = scaler.transform(X_arr).astype(np.float32)
                pm = torch.sigmoid(mlp(torch.from_numpy(xs))).numpy()
            probs += (1.0 - self.mlp_weight) * pg + self.mlp_weight * pm
        return probs / float(len(self.fold_models))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """NB30: Standard Expected Calibration Error over uniform probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp[mask]))
        ece += (cnt / float(len(yt))) * abs(acc - conf)
    return float(ece)


class TemperatureScaler:
    """NB30: Fit scalar temperature T > 0 on OOF logits to minimize NLL & reduce ECE."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        lg = np.asarray(logits, dtype=np.float64)
        yt = np.asarray(y_true, dtype=np.float64)
        if len(lg) < 4:
            self.temperature = 1.0
            return self.temperature

        def nll(temp: float) -> float:
            scaled = np.clip(lg / max(1e-3, temp), -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-scaled))
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            return float(-np.mean(yt * np.log(probs) + (1.0 - yt) * np.log(1.0 - probs)))

        res = optimize.minimize_scalar(nll, bounds=(0.15, 8.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self.temperature

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.clip(np.asarray(logits, dtype=np.float64) / max(1e-3, self.temperature), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-scaled))

    def transform_probs(self, probs: np.ndarray) -> np.ndarray:
        return self.transform_logits(_prob_to_logit(probs))


@dataclass(frozen=True)
class EventProposal:
    t: float
    x: float
    y: float
    prob: float
    source: str
    weight: float = 1.0


@dataclass(frozen=True)
class FusedEvent:
    t: float
    x: float
    y: float
    score: float
    support_count: int
    sources: tuple[str, ...]


def wbf_1d_events(
    proposals: Sequence[EventProposal],
    max_dt: float = 1.5,
    max_dist_px: float = 35.0,
    total_branch_weight: float | None = None,
    min_score: float = 0.0,
) -> list[FusedEvent]:
    """NB31: 1D Spatiotemporal Weighted Boxes Fusion across multi-branch event proposals."""
    if not proposals:
        return []
    ordered = sorted(proposals, key=lambda p: -(float(p.prob) * float(p.weight)))
    clusters: list[list[EventProposal]] = []

    for prop in ordered:
        best_c_idx = -1
        best_cost = float("inf")
        for c_idx, cl in enumerate(clusters):
            w_sum = sum(p.prob * p.weight for p in cl) + 1e-8
            c_t = sum(p.t * p.prob * p.weight for p in cl) / w_sum
            c_x = sum(p.x * p.prob * p.weight for p in cl) / w_sum
            c_y = sum(p.y * p.prob * p.weight for p in cl) / w_sum
            dt = abs(prop.t - c_t)
            dist = hypot(prop.x - c_x, prop.y - c_y)
            if dt <= max_dt and dist <= max_dist_px:
                cost = dt / max(1e-3, max_dt) + dist / max(1.0, max_dist_px)
                if cost < best_cost:
                    best_cost = cost
                    best_c_idx = c_idx
        if best_c_idx >= 0:
            clusters[best_c_idx].append(prop)
        else:
            clusters.append([prop])

    # Determine denominator for multi-source agreement weighting
    if total_branch_weight is None:
        by_src_w: dict[str, float] = {}
        for p in ordered:
            by_src_w[p.source] = max(by_src_w.get(p.source, 0.0), float(p.weight))
        denom_w = max(1e-6, sum(by_src_w.values()))
    else:
        denom_w = max(1e-6, float(total_branch_weight))

    fused: list[FusedEvent] = []
    for cl in clusters:
        # Keep highest-confidence proposal per source inside one cluster (standard WBF dedup)
        best_by_src: dict[str, EventProposal] = {}
        for p in cl:
            if p.source not in best_by_src or p.prob > best_by_src[p.source].prob:
                best_by_src[p.source] = p
        uniq = list(best_by_src.values())
        w_sum = sum(p.prob * p.weight for p in uniq) + 1e-8
        t_star = sum(p.t * p.prob * p.weight for p in uniq) / w_sum
        x_star = sum(p.x * p.prob * p.weight for p in uniq) / w_sum
        y_star = sum(p.y * p.prob * p.weight for p in uniq) / w_sum
        weighted_sum = sum(p.prob * p.weight for p in uniq)
        score = float(weighted_sum / denom_w) if len(best_by_src) > 1 or denom_w > 1.5 else float(uniq[0].prob)
        if score >= min_score:
            fused.append(FusedEvent(
                t=float(t_star),
                x=float(x_star),
                y=float(y_star),
                score=float(score),
                support_count=len(uniq),
                sources=tuple(sorted(best_by_src.keys())),
            ))

    fused.sort(key=lambda e: e.t)
    return fused
