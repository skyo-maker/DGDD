"""ONNX inference shared by the ball, table, person and pose detectors."""
from functools import cache
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .runtime import DEFAULT_STORE, device_mode, use_local_runtime

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


@cache
def _runtime():
    use_local_runtime()
    import onnxruntime
    return onnxruntime


def _windows_cuda_device():
    # A CUDA-enabled wheel advertises CUDA even when Windows stopped the GPU.
    import ctypes
    from importlib.util import find_spec

    # On a new GPU the driver may compile kernels on first use. Reuse them
    # between the diagnostic, CLI and web server, even in a limited profile.
    if "CUDA_CACHE_PATH" not in os.environ:
        cache_dir = DEFAULT_STORE / "cuda-cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # A read-only checkout can still use the driver's default.
        else:
            os.environ["CUDA_CACHE_PATH"] = str(cache_dir)
    driver = ctypes.WinDLL("nvcuda.dll")
    error = driver.cuInit(0)
    if error == 100:
        raise RuntimeError("CUDA 未发现可用显卡（cuInit 100），请检查 Windows 设备管理器和 NVIDIA 驱动")
    if error:
        raise RuntimeError(f"CUDA 初始化失败（cuInit {error}）")
    # ORT preloads cuDNN from PyTorch, but misses the runtime compiler
    # used by some cuDNN kernels. Keep the lookup local to this process.
    torch = find_spec("torch")
    if torch and torch.origin:
        lib = Path(torch.origin).parent / "lib"
        nvrtc = lib / "nvrtc64_120_0.dll"
        if nvrtc.is_file():
            ctypes.WinDLL(str(nvrtc))
    name = ctypes.create_string_buffer(256)
    if driver.cuDeviceGetName(name, len(name), 0) == 0:
        return name.value.decode(errors="replace")
    return "CUDA:0"


@cache
def _cuda_status():
    ort = _runtime()
    if CUDA not in ort.get_available_providers():
        return False, "当前 ONNX Runtime 不支持 CUDA"
    try:
        name = _windows_cuda_device() if sys.platform == "win32" else "CUDA:0"
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except (OSError, RuntimeError) as exc:
        return False, str(exc)
    return True, name


def backend():
    mode = device_mode()
    if mode == "cpu":
        return CPU, "已指定 CPU"
    available, detail = _cuda_status()
    if not available and mode == "cuda":
        raise RuntimeError(detail)
    return (CUDA if available else CPU), detail


class Model:
    """One float input per model. Retry the same tensor on CPU in auto mode."""

    def __init__(self, path, threads=3, outputs=None, profile=None):
        self.path = Path(path)
        self.outputs = outputs
        self.options = _runtime().SessionOptions()
        self.options.intra_op_num_threads = threads
        if profile is not None:
            self.options.enable_profiling = True
            self.options.profile_file_prefix = str(profile)
        provider, _ = backend()
        if provider == CUDA:
            try:
                self._open(CUDA)
            except Exception as exc:
                self._fallback(exc)
        else:
            self._open(CPU)
        self.input = self.session.get_inputs()[0]
        self._reported = False

    def _open(self, provider):
        # Avoid exhaustive convolution benchmarking for short clips. Keep
        # FP32 precision near the heatmap and pose confidence thresholds.
        providers = [CPU]
        if provider == CUDA:
            providers.insert(0, (CUDA, {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"}))
        session = _runtime().InferenceSession(str(self.path), sess_options=self.options,
                                              providers=providers)
        if provider == CUDA and CUDA not in session.get_providers():
            raise RuntimeError("ONNX Runtime 未能启用 CUDA，请检查 CUDA/cuDNN 依赖")
        session.disable_fallback()
        self.session = session
        self.provider = provider

    def _fallback(self, error):
        if device_mode() == "cuda":
            raise RuntimeError(f"{self.path.name} CUDA 推理失败：{error}") from error
        print(f"{self.path.name} 回退到 CPU：{error}", file=sys.stderr, flush=True)
        self._open(CPU)

    def __call__(self, tensor):
        feed = {self.input.name: tensor}
        try:
            result = self.session.run(self.outputs, feed)
        except Exception as exc:
            if self.provider != CUDA:
                raise
            self._fallback(exc)
            result = self.session.run(self.outputs, feed)
        if not self._reported:
            print(f"[Rally3D] {self.path.name} · {self.provider}", flush=True)
            self._reported = True
        return result[0] if self.outputs is None else result


def _node_counts(events):
    nodes = [e["args"] for e in events if e.get("cat") == "Node"
             and e.get("args", {}).get("provider")
             and not e["args"].get("op_name", "").startswith("Memcpy")]
    return sum(n["provider"] == CUDA for n in nodes), len(nodes)


def check_gpu():
    """Verify real CUDA computation, excluding mere host/device copies."""
    from .geometry.table import TABLE_MODEL
    from .players import POSE_MODEL, POSE_OUTPUTS, weights_path
    from .tracking.ball import DEFAULT_MODEL

    ort = _runtime()
    print(f"ONNX Runtime {ort.__version__} · {ort.__file__}", flush=True)
    provider, detail = backend()
    print(f"推理设备候选 {provider} · {detail}", flush=True)
    passed = True
    with TemporaryDirectory() as directory:
        for path in (DEFAULT_MODEL, TABLE_MODEL, weights_path(), POSE_MODEL):
            model = Model(path, outputs=POSE_OUTPUTS if path == POSE_MODEL else None,
                          profile=Path(directory) / path.stem)
            shape = [d if isinstance(d, int) else 1 for d in model.input.shape]
            model(np.zeros(shape, np.float32))
            trace = Path(model.session.end_profiling())
            events = json.loads(trace.read_text(encoding="utf-8"))
            count, total = _node_counts(events)
            print(f"  CUDA 计算节点 {count}/{total}", flush=True)
            passed &= count > 0
            del model
    if not passed:
        raise RuntimeError("独显自检未通过。只有四个模型都实际执行了 CUDA 计算才算通过。")
    print("独显自检通过，四个模型均已执行 CUDA 计算。")
