"""NB45: YAML-driven modular atomic plugin architecture with unified 2D/3D PipelineState."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from core.types import Landing
from .event_logic import infer_events
from .robustness_p3 import lock_deterministic_seeds, split_by_shot_boundaries
from .trajectory_viterbi import BallPoint


def _parse_yaml_scalar(val: str) -> Any:
    s = val.strip()
    if s in ("true", "True", "yes"):
        return True
    if s in ("false", "False", "no"):
        return False
    if s in ("null", "None", "~"):
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load YAML config using PyYAML if installed, or pure-Python indented YAML subset parser."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        pass

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        no_comment = raw_line.split("#", 1)[0].rstrip()
        if not no_comment.strip():
            continue
        indent = len(no_comment) - len(no_comment.lstrip(" "))
        stripped = no_comment.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            sub: dict[str, Any] = {}
            parent[key] = sub
            stack.append((indent, sub))
        else:
            parent[key] = _parse_yaml_scalar(rest)
    return root


def yaml_to_inference_config(yaml_cfg: Mapping[str, Any], base_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Translate structured `pipeline.yaml` plugin tree into flat `configs/inference.json` dict."""
    cfg = dict(base_cfg or {})
    p = yaml_cfg.get("plugins", yaml_cfg)
    if "deterministic_seed" in yaml_cfg:
        cfg["deterministic_seed"] = int(yaml_cfg["deterministic_seed"])

    def _on(name: str, default: bool = False) -> bool:
        node = p.get(name, {})
        if isinstance(node, Mapping):
            return bool(node.get("enabled", default))
        return bool(default)

    cfg["use_viterbi_trajectory"] = _on("viterbi_trajectory", False)
    cfg["use_static_distractor_map"] = bool(p.get("viterbi_trajectory", {}).get("static_distractor_map", True))
    cfg["use_glare_gate"] = _on("glare_gate", False)
    cfg["use_shot_cut_reset"] = _on("shot_boundary", True)
    cfg["use_dead_ball_chunking"] = _on("dead_ball_chunking", True)
    cfg["dead_ball_gap_frames"] = float(p.get("dead_ball_chunking", {}).get("max_gap_frames", 20.0))

    aw = p.get("adaptive_window", {})
    cfg["use_adaptive_window"] = bool(aw.get("enabled", True))
    cfg["k_side_max"] = int(aw.get("k_side_max", 2))
    cfg["max_side_span"] = float(aw.get("max_side_span", 3.5))

    vb = p.get("vectorized_ballistics", {})
    cfg["use_vectorized_fit"] = bool(vb.get("enabled", True))
    cfg["use_loo_outlier"] = bool(vb.get("use_loo_outlier", True))
    cfg["use_dual_kink_bic"] = bool(vb.get("use_dual_kink_bic", True))
    cfg["use_physical_time"] = bool(vb.get("use_physical_time", True))
    cfg["frame_round_mode"] = str(vb.get("frame_round_mode", "round_delta"))
    cfg["frame_round_delta"] = float(vb.get("frame_round_delta", 0.15))

    cfg["use_short_gap_inpaint"] = _on("short_gap_inpaint", False)
    cfg["inpaint_max_gap"] = int(p.get("short_gap_inpaint", {}).get("max_gap", 5))
    cfg["use_player_context"] = _on("player_context", False)
    cfg["player_interval"] = int(p.get("player_context", {}).get("player_interval", 3))
    cfg["wrist_repulsion_thresh"] = float(p.get("player_context", {}).get("wrist_repulsion_thresh", 0.85))
    cfg["use_patch_verifier"] = _on("patch_verifier", False)
    cfg["use_shadow_channel"] = bool(p.get("patch_verifier", {}).get("use_shadow_channel", True))
    cfg["use_audio_verifier"] = _on("audio_verifier", False)
    cfg["use_temporal_event_head"] = _on("temporal_events", False)
    cfg["use_wbf_1d"] = _on("wbf_1d", False)

    rg = p.get("rally_grammar", {})
    cfg["use_rally_grammar_hmm"] = bool(rg.get("enabled", True))
    cfg["use_grammar_half_rescue"] = bool(rg.get("use_half_rescue", False))
    cfg["use_invalid_subclassifier"] = bool(rg.get("use_invalid_subclassifier", False))
    cfg["spatial_align_mode"] = str(p.get("spatial_alignment", {}).get("mode", "contact"))
    cfg["use_3d_plugin"] = _on("plugin_3d_lift", False)
    return cfg


@dataclass
class PipelineState:
    """Unified structured 2D/3D intermediate & final output state exposed by AtomicPipeline."""

    video_id: str
    n_frames: int
    width: int
    height: int
    shot_segments: list[tuple[int, int]]
    cleaned_2d_points: list[BallPoint]
    candidate_records: list[dict[str, Any]]
    landings_px: list[Landing]
    landings_3d_cm: list[dict[str, float]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _default_3d_table_lift(
    landings: Sequence[Landing],
    polygon: np.ndarray | None,
    table_box: Sequence[float] | None,
    plugin_cfg: Mapping[str, Any],
) -> list[dict[str, float]]:
    """Lightweight planar fallback lifting 2D pixel contacts to table (X_cm, Y_cm, Z=0)."""
    length_cm = float(plugin_cfg.get("table_length_cm", 274.0))
    width_cm = float(plugin_cfg.get("table_width_cm", 152.5))
    if polygon is not None and len(polygon) >= 3:
        poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
        x1, y1 = float(np.min(poly[:, 0])), float(np.min(poly[:, 1]))
        x2, y2 = float(np.max(poly[:, 0])), float(np.max(poly[:, 1]))
    elif table_box is not None:
        x1, y1, x2, y2 = float(table_box[0]), float(table_box[1]), float(table_box[2]), float(table_box[3])
    else:
        x1, y1, x2, y2 = 400.0, 350.0, 1520.0, 750.0
    tw = max(20.0, x2 - x1)
    th = max(20.0, y2 - y1)
    out = []
    for e in landings:
        u = float(np.clip((e.x - x1) / tw, -0.2, 1.2)) - 0.5
        v = float(np.clip((e.y - y1) / th, -0.2, 1.2)) - 0.5
        out.append({
            "frame_id": int(e.frame_id),
            "x_cm": round(u * length_cm, 2),
            "y_cm": round(v * width_cm, 2),
            "z_cm": 0.0,
        })
    return out


class AtomicPipeline:
    """NB45: Single-YAML atomic orchestrator supporting live 2D/3D plugin toggling."""

    def __init__(self, yaml_path: str | Path | None = None, overrides: Mapping[str, Any] | None = None):
        if yaml_path is None:
            yaml_path = Path(__file__).resolve().parent / "configs" / "pipeline.yaml"
        self.yaml_cfg = load_yaml_config(yaml_path) if Path(yaml_path).is_file() else {}
        if overrides:
            self._deep_merge(self.yaml_cfg, overrides)
        self.inf_cfg = yaml_to_inference_config(self.yaml_cfg)
        self.custom_plugins: dict[str, Callable[..., Any]] = {}
        lock_deterministic_seeds(int(self.inf_cfg.get("deterministic_seed", 42)))

    @staticmethod
    def _deep_merge(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
        for k, v in src.items():
            if isinstance(v, Mapping) and isinstance(dst.get(k), dict):
                AtomicPipeline._deep_merge(dst[k], v)
            else:
                dst[k] = v

    def register_plugin(self, name: str, fn: Callable[..., Any]) -> None:
        self.custom_plugins[str(name)] = fn

    def run_video(
        self,
        video_id: str,
        points: Sequence[BallPoint],
        width: int,
        height: int,
        n_frames: int,
        table_observations=None,
        polygon=None,
        polygon_box=None,
        shot_cut_frames: Sequence[int] | None = None,
        fps: float = 25.0,
        **kwargs: Any,
    ) -> PipelineState:
        shots = (
            split_by_shot_boundaries(n_frames, shot_cut_frames)
            if (self.inf_cfg.get("use_shot_cut_reset", True) and shot_cut_frames)
            else [(0, max(1, int(n_frames)))]
        )
        all_landings: list[Landing] = []
        all_details: list[dict[str, Any]] = []
        for s0, s1 in shots:
            sub_pts = [p for p in points if s0 <= p.frame_id < s1]
            if not sub_pts:
                continue
            ev_s, det_s = infer_events(
                sub_pts, width, height, n_frames, table_observations,
                polygon, polygon_box, self.inf_cfg, fps=fps, return_details=True, **kwargs,
            )
            all_landings.extend(ev_s)
            all_details.extend(det_s)

        all_landings.sort(key=lambda e: e.frame_id)
        landings_3d: list[dict[str, float]] = []
        if self.inf_cfg.get("use_3d_plugin", False):
            lift_fn = self.custom_plugins.get("plugin_3d_lift")
            p3_cfg = self.yaml_cfg.get("plugins", {}).get("plugin_3d_lift", {})
            if lift_fn is not None:
                landings_3d = lift_fn(all_landings, polygon, polygon_box, p3_cfg)
            else:
                landings_3d = _default_3d_table_lift(all_landings, polygon, polygon_box, p3_cfg)

        return PipelineState(
            video_id=video_id,
            n_frames=n_frames,
            width=width,
            height=height,
            shot_segments=shots,
            cleaned_2d_points=list(points),
            candidate_records=all_details,
            landings_px=all_landings,
            landings_3d_cm=landings_3d,
            diagnostics={
                "use_vectorized_fit": self.inf_cfg.get("use_vectorized_fit"),
                "use_rally_grammar_hmm": self.inf_cfg.get("use_rally_grammar_hmm"),
                "use_3d_plugin": self.inf_cfg.get("use_3d_plugin"),
            },
        )
