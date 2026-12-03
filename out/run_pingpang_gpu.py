"""Run the reference landing algorithm on an RTX 5060 via ONNX Runtime CUDA.

This local adapter replaces TensorRT model loading only. The official runner,
PyAV CPU decoder, and reference landing logic remain unchanged.
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "out" / "pydeps"))
sys.path.insert(0, str(ROOT / "out" / "pydeps_gpu"))
sys.path.insert(0, str(ROOT / "participant" / "pingpang"))

import torch  # noqa: E402 - load CUDA and cuDNN DLLs for ONNX Runtime
import onnxruntime as ort  # noqa: E402
from core import trt  # noqa: E402
from run import main  # noqa: E402


class GpuModel:
    def __init__(self, onnx_path):
        assert torch.cuda.is_available(), "CUDA GPU is unavailable"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=options,
            providers=["CUDAExecutionProvider"],
        )
        assert "CUDAExecutionProvider" in self.session.get_providers()

    def infer(self, x):
        return self.session.run(None, {"input": x})[0]


def load_gpu(onnx_path, trt_cache, input_name, shape, fp16=True, log=print):
    del trt_cache, input_name, shape, fp16, log
    return GpuModel(onnx_path), "gpu_onnxruntime"


trt.load_or_build = load_gpu

if __name__ == "__main__":
    raise SystemExit(main([
        "--input", str(ROOT / "participant" / "pingpang" / "public_data"),
        "--output", str(ROOT / "out" / "pingpang_gpu_ort"),
        "--solution", "participant.solution:Solution",
        "--decoder", "cpu",
    ]))
