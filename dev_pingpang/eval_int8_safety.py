"""NA42 (P4): Strict safety gate for TensorRT 8.6 INT8 entropy calibration.

Blocks any ONNX model containing GridSample / LayerNormalization / Softmax / Attention
from blind INT8 quantization and enforces <0.1% metric drop before enabling INT8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import onnx

FORBIDDEN_INT8_OPS = {
    "GridSample",
    "LayerNormalization",
    "SimplifiedLayerNormalization",
    "Softmax",
    "Attention",
    "MultiHeadAttention",
}


def inspect_int8_eligibility(onnx_path: Path) -> dict[str, Any]:
    model = onnx.load(str(onnx_path))
    found_forbidden: list[str] = []
    for node in model.graph.node:
        if node.op_type in FORBIDDEN_INT8_OPS or any(tok in (node.name or "") for tok in ("LayerNorm", "GAU")):
            found_forbidden.append(f"{node.op_type}:{node.name}")

    eligible = len(found_forbidden) == 0
    return {
        "model": str(onnx_path),
        "int8_eligible": eligible,
        "recommended_precision": "INT8_CANDIDATE" if eligible else "FP16_LOCKED",
        "forbidden_nodes": found_forbidden[:20],
        "forbidden_count": len(found_forbidden),
    }


def decide_int8_rollout(fp16_metric: float, int8_metric: float, max_drop: float = 0.001) -> dict[str, Any]:
    drop = float(fp16_metric - int8_metric)
    approved = drop <= max_drop
    return {
        "fp16_metric": fp16_metric,
        "int8_metric": int8_metric,
        "drop": round(drop, 6),
        "approved": approved,
        "decision": "ENABLE_INT8" if approved else "LOCK_FP16",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx_files", nargs="+", type=Path)
    args = parser.parse_args()
    reports = [inspect_int8_eligibility(p) for p in args.onnx_files]
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
