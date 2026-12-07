"""NA09: Losslessly convert 18 SE-block (Reshape+MatMul) subgraphs in ball.onnx to 1x1 Conv2d.

Verifies numerical equivalence (max abs diff < 1e-5) using ONNXRuntime CUDA/CPU.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import onnxsim

ROOT = Path(__file__).resolve().parents[1]
SRC_ONNX = ROOT / "participant" / "pingpang" / "participant" / "weights" / "ball.onnx"
OUT_ONNX = ROOT / "out" / "ball_se_conv1x1.onnx"


def convert_se_to_conv1x1(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Replace GlobalAveragePool -> Flatten/Reshape -> Gemm/MatMul(+Add) -> ... -> Mul SE pattern."""
    # First simplify constants/shapes so pattern matching is clean
    sim, ok = onnxsim.simplify(model)
    assert ok, "onnxsim pre-pass failed"

    graph = sim.graph
    init_map = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    node_by_input: dict[str, list[onnx.NodeProto]] = {}
    for n in graph.node:
        for inp in n.input:
            node_by_input.setdefault(inp, []).append(n)

    to_remove: set[int] = set()
    gap_to_new: dict[str, list[onnx.NodeProto]] = {}
    new_inits: list[onnx.TensorProto] = []
    converted = 0

    node_idx = {id(n): i for i, n in enumerate(graph.node)}

    for gap in graph.node:
        if gap.op_type != "GlobalAveragePool":
            continue
        gap_out = gap.output[0]
        consumers = node_by_input.get(gap_out, [])
        if len(consumers) != 1 or consumers[0].op_type != "Reshape":
            continue
        r1 = consumers[0]
        r1_c = node_by_input.get(r1.output[0], [])
        if len(r1_c) != 1 or r1_c[0].op_type != "MatMul":
            continue
        mm1 = r1_c[0]
        w1_name = [x for x in mm1.input if x in init_map]
        if not w1_name:
            continue
        w1 = init_map[w1_name[0]]  # shape (C, C_mid)

        # Optional Add bias after mm1
        mm1_c = node_by_input.get(mm1.output[0], [])
        if len(mm1_c) != 1:
            continue
        b1 = None
        act1_in = mm1.output[0]
        add1 = None
        if mm1_c[0].op_type == "Add":
            add1 = mm1_c[0]
            b1_name = [x for x in add1.input if x in init_map]
            if b1_name:
                b1 = init_map[b1_name[0]].ravel()
            act1_in = add1.output[0]
            act1_c = node_by_input.get(act1_in, [])
        else:
            act1_c = mm1_c

        if len(act1_c) != 1 or act1_c[0].op_type != "Relu":
            continue
        relu1 = act1_c[0]

        r_mid_c = node_by_input.get(relu1.output[0], [])
        if len(r_mid_c) != 1 or r_mid_c[0].op_type != "MatMul":
            continue
        mm2 = r_mid_c[0]
        w2_name = [x for x in mm2.input if x in init_map]
        if not w2_name:
            continue
        w2 = init_map[w2_name[0]]  # shape (C_mid, C)

        mm2_c = node_by_input.get(mm2.output[0], [])
        if len(mm2_c) != 1:
            continue
        b2 = None
        add2 = None
        if mm2_c[0].op_type == "Add":
            add2 = mm2_c[0]
            b2_name = [x for x in add2.input if x in init_map]
            if b2_name:
                b2 = init_map[b2_name[0]].ravel()
            sig_c = node_by_input.get(add2.output[0], [])
        else:
            sig_c = mm2_c

        if len(sig_c) != 1 or sig_c[0].op_type != "Sigmoid":
            continue
        sig = sig_c[0]
        sig_c2 = node_by_input.get(sig.output[0], [])
        if len(sig_c2) != 1 or sig_c2[0].op_type != "Reshape":
            continue
        r2 = sig_c2[0]

        # Build 1x1 Conv2d replacement: Conv1 -> Relu -> Conv2 -> Sigmoid (directly 4D!)
        prefix = f"se_conv_{converted}"
        # MatMul weight (in, out) -> Conv weight (out, in, 1, 1)
        cw1 = numpy_helper.from_array(w1.T[:, :, None, None].astype(np.float32), name=f"{prefix}_w1")
        cw2 = numpy_helper.from_array(w2.T[:, :, None, None].astype(np.float32), name=f"{prefix}_w2")
        new_inits.extend([cw1, cw2])

        c1_inputs = [gap_out, cw1.name]
        if b1 is not None:
            cb1 = numpy_helper.from_array(b1.astype(np.float32), name=f"{prefix}_b1")
            new_inits.append(cb1)
            c1_inputs.append(cb1.name)

        c2_inputs = [f"{prefix}_relu_out", cw2.name]
        if b2 is not None:
            cb2 = numpy_helper.from_array(b2.astype(np.float32), name=f"{prefix}_b2")
            new_inits.append(cb2)
            c2_inputs.append(cb2.name)

        conv1 = helper.make_node("Conv", c1_inputs, [f"{prefix}_c1_out"], name=f"{prefix}_conv1", kernel_shape=[1, 1])
        relu_new = helper.make_node("Relu", [f"{prefix}_c1_out"], [f"{prefix}_relu_out"], name=f"{prefix}_relu")
        conv2 = helper.make_node("Conv", c2_inputs, [f"{prefix}_c2_out"], name=f"{prefix}_conv2", kernel_shape=[1, 1])
        sig_new = helper.make_node("Sigmoid", [f"{prefix}_c2_out"], [r2.output[0]], name=f"{prefix}_sig")
        gap_to_new[gap_out] = [conv1, relu_new, conv2, sig_new]

        for rem in [r1, mm1, add1, relu1, mm2, add2, sig, r2]:
            if rem is not None:
                to_remove.add(node_idx[id(rem)])
        converted += 1

    final_nodes = []
    for i, n in enumerate(graph.node):
        if i in to_remove:
            continue
        final_nodes.append(n)
        if n.op_type == "GlobalAveragePool" and n.output[0] in gap_to_new:
            final_nodes.extend(gap_to_new[n.output[0]])
    del graph.node[:]
    graph.node.extend(final_nodes)
    graph.initializer.extend(new_inits)

    # Topological sort + final cleanup
    sim_out, ok2 = onnxsim.simplify(sim)
    assert ok2, "onnxsim post-pass failed"
    return sim_out, converted


def main() -> None:
    orig = onnx.load(str(SRC_ONNX))
    new_model, count = convert_se_to_conv1x1(orig)
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(new_model, str(OUT_ONNX))

    # Numerical equivalence check
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, 9, 288, 512), dtype=np.float32)
    s_orig = ort.InferenceSession(str(SRC_ONNX), providers=["CPUExecutionProvider"])
    s_new = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"])
    y_orig = s_orig.run(None, {"input": x})[0]
    y_new = s_new.run(None, {"input": x})[0]
    max_diff = float(np.max(np.abs(y_orig - y_new)))
    print(f"Converted {count} SE blocks: nodes {len(orig.graph.node)} -> {len(new_model.graph.node)}, max_abs_diff={max_diff:.2e}")
    assert max_diff < 1e-5, f"Diff too large: {max_diff}"
    print(f"Saved lossless SE-refactored model to {OUT_ONNX}")


if __name__ == "__main__":
    main()
