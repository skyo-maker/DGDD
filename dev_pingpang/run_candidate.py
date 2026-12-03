"""Local Windows GPU adapter for the unchanged official runner.

The submitted Solution still uses the official TensorRT loader.  This adapter
only substitutes the locally available ONNX Runtime CUDA backend for testing.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "out" / "pydeps_gpu"), str(ROOT / "out" / "pydeps"),
                str(ROOT / "participant" / "pingpang")]

import torch  # noqa: E402,F401
import onnxruntime as ort  # noqa: E402
from core import trt  # noqa: E402
from run import main  # noqa: E402


class GpuModel:
    def __init__(self, onnx_path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                            providers=["CUDAExecutionProvider"])
        assert "CUDAExecutionProvider" in self.session.get_providers()

    def infer(self, x):
        return self.session.run(None, {"input": x})[0]


def load_gpu(onnx_path, trt_cache, input_name, shape, fp16=True, log=print):
    return GpuModel(onnx_path), "gpu_onnxruntime_local"


trt.load_or_build = load_gpu

if __name__ == "__main__":
    raise SystemExit(main([
        "--input", str(ROOT / "participant" / "pingpang" / "public_data"),
        "--output", str(ROOT / "out" / "pingpang_threaded"),
        "--solution", "participant.solution:Solution", "--decoder", "cpu",
    ]))
