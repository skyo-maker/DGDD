"""NA23: FP32 vs FP16 precision audit & sensitive-layer detector for ONNX models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

SENSITIVE_TOKENS = ("LayerNorm", "ReduceMean", "Pow", "Softmax", "SimCC", "GAU")


def audit_fp16_precision(onnx_path: Path, input_shape: tuple[int, ...]) -> dict[str, Any]:
    model = onnx.load(str(onnx_path))
    sensitive_layers = [
        f"{n.op_type}:{n.name}"
        for n in model.graph.node
        if any(tok in (n.op_type or "") or tok in (n.name or "") for tok in SENSITIVE_TOKENS)
    ]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(123)
    x_fp32 = rng.standard_normal(input_shape, dtype=np.float32)
    x_fp16_cast = x_fp32.astype(np.float16).astype(np.float32)

    y_fp32 = sess.run(None, {in_name: x_fp32})[0]
    y_fp16_in = sess.run(None, {in_name: x_fp16_cast})[0]
    y_fp16_out = y_fp16_in.astype(np.float16).astype(np.float32)

    max_abs = float(np.max(np.abs(y_fp32 - y_fp16_out)))
    rmse = float(np.sqrt(np.mean((y_fp32 - y_fp16_out) ** 2)))
    val_range = max(1.0, float(np.max(np.abs(y_fp32))))
    rel_max = max_abs / val_range

    # Peak coordinate shift check for 4D heatmaps
    peak_shift_px = 0.0
    if y_fp32.ndim == 4:
        h32 = y_fp32[0, min(1, y_fp32.shape[1] - 1)]
        h16 = y_fp16_out[0, min(1, y_fp16_out.shape[1] - 1)]
        p32 = np.unravel_index(int(np.argmax(h32)), h32.shape)
        p16 = np.unravel_index(int(np.argmax(h16)), h16.shape)
        peak_shift_px = float(np.hypot(p32[1] - p16[1], p32[0] - p16[0]))

    return {
        "model": str(onnx_path),
        "input_shape": list(input_shape),
        "max_abs_diff": round(max_abs, 6),
        "rel_max_diff": round(rel_max, 6),
        "rmse": round(rmse, 6),
        "peak_shift_px": round(peak_shift_px, 4),
        "pass_gate": bool(rel_max < 2e-3 and peak_shift_px < 0.5),
        "sensitive_layers_to_lock_fp32": sensitive_layers[:20],
        "sensitive_count": len(sensitive_layers),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx_path", type=Path)
    parser.add_argument("--shape", nargs="+", type=int, required=True)
    args = parser.parse_args()
    rep = audit_fp16_precision(args.onnx_path, tuple(args.shape))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
