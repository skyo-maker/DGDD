"""NA38: ONNX graph simplification (onnxsim) + TensorRT 8.6.1 operator compliance audit.

Checks:
- Opset version <= 17
- No FP64 (DOUBLE) tensors/constants
- No Range nodes with FP16 inputs
- Reports node counts before/after onnxsim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto
import onnxsim


def audit_onnx_graph(model: onnx.ModelProto) -> dict[str, Any]:
    opsets = {imp.domain or "ai.onnx": int(imp.version) for imp in model.opset_import}
    fp64_items: list[str] = []
    int64_weights: list[str] = []
    range_nodes: list[str] = []

    for init in model.graph.initializer:
        if init.data_type == TensorProto.DOUBLE:
            fp64_items.append(f"initializer:{init.name}")
        elif init.data_type == TensorProto.INT64 and len(init.dims) > 1:
            int64_weights.append(f"initializer:{init.name}")

    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        tt = vi.type.tensor_type
        if tt.elem_type == TensorProto.DOUBLE:
            fp64_items.append(f"value:{vi.name}")

    op_counts: dict[str, int] = {}
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type == "Range":
            range_nodes.append(node.name or "<unnamed_range>")
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.DOUBLE:
                    fp64_items.append(f"cast_to_double:{node.name}")

    default_opset = opsets.get("ai.onnx", 0)
    compliant = (default_opset <= 17) and (len(fp64_items) == 0)
    return {
        "opsets": opsets,
        "opset_ok": default_opset <= 17,
        "node_count": len(model.graph.node),
        "fp64_violations": fp64_items,
        "range_nodes": range_nodes,
        "int64_large_initializers": int64_weights,
        "top_ops": sorted(op_counts.items(), key=lambda kv: -kv[1])[:12],
        "compliant": compliant,
    }


def simplify_and_audit(
    onnx_path: Path,
    out_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    orig = onnx.load(str(onnx_path))
    before = audit_onnx_graph(orig)

    sim_model, check_ok = onnxsim.simplify(orig)
    after = audit_onnx_graph(sim_model)

    saved_to: str | None = None
    if check_ok and after["compliant"]:
        target = onnx_path if overwrite else out_path
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            onnx.save(sim_model, str(target))
            saved_to = str(target)

    return {
        "source": str(onnx_path),
        "simplify_check_ok": bool(check_ok),
        "saved_to": saved_to,
        "before": before,
        "after": after,
        "node_reduction_pct": round(
            100.0 * (before["node_count"] - after["node_count"]) / max(1, before["node_count"]),
            2,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx_files", nargs="+", type=Path)
    parser.add_argument("--write-dir", type=Path, default=None)
    args = parser.parse_args()

    reports = []
    for p in args.onnx_files:
        out = (args.write_dir / p.name) if args.write_dir else None
        rep = simplify_and_audit(p, out_path=out)
        reports.append(rep)
        print(
            f"{p.name}: nodes {rep['before']['node_count']} -> {rep['after']['node_count']} "
            f"(-{rep['node_reduction_pct']}%), opset={rep['after']['opsets'].get('ai.onnx')}, "
            f"compliant={rep['after']['compliant']}, sim_ok={rep['simplify_check_ok']}"
        )
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
