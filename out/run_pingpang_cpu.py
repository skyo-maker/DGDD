"""Run the unchanged pingpang reference solution with a local CPU ONNX backend.

The official baseline expects TensorRT and CUDA. This adapter replaces only the
model-loading backend for a local functional test; run.py, the decoder, and the
reference landing logic stay unchanged.
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "out" / "pydeps"))
sys.path.insert(0, str(ROOT / "participant" / "pingpang"))

import onnxruntime as ort  # noqa: E402
from core import trt  # noqa: E402
from run import main  # noqa: E402


class CpuModel:
    def __init__(self, onnx_path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def infer(self, x):
        return self.session.run(None, {"input": x})[0]


def load_cpu(onnx_path, trt_cache, input_name, shape, fp16=True, log=print):
    del trt_cache, input_name, shape, fp16, log
    return CpuModel(onnx_path), "cpu_onnxruntime"


trt.load_or_build = load_cpu

if __name__ == "__main__":
    raise SystemExit(main([
        "--input", str(ROOT / "participant" / "pingpang" / "public_data"),
        "--output", str(ROOT / "out" / "pingpang_cpu_ort"),
        "--solution", "participant.solution:Solution",
        "--decoder", "cpu",
    ]))
