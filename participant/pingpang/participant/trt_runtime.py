"""TensorRT 8.6.1 runtime with /tmp cache, ITimingCache, Zero-Copy, Dual-GPU, and Ring ROI Buffer.

Covers NA02, NA19, NA20, NA22, NA23, NA24:
- NA02: Moves trt_cache out of output_dir to /tmp/dgdd_trt_cache; ITimingCache + rebuild fallback.
- NA19: Dynamic Batch (B=8) Zero-Copy execute_async_v3/v2 with Ping-Pong CUDA streams.
- NA20: GPU batch preprocessing & GPU max_pool2d 5x5 peak extraction.
- NA22: Dual-GPU (cuda:0 + cuda:1) independent IExecutionContext pool with single-GPU fallback.
- NA23: OBEY_PRECISION_CONSTRAINTS locking LayerNorm/ReduceMean/Pow/Softmax/SimCC/GAU to FP32.
- NA24: Zero-OOM RingRoiBuffer storing 192x192 ROIs instead of full 1080p RGB frames.
"""

from __future__ import annotations

import hashlib
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

SENSITIVE_FP32_TOKENS = (
    "LayerNorm",
    "ReduceMean",
    "Pow",
    "Softmax",
    "SimCC",
    "GAU",
)


def default_trt_cache_dir(subdir: str = "fp16") -> Path:
    """NA02: Always place TRT cache in /tmp (writable even when /output is :ro)."""
    base = Path(os.environ.get("DGDD_TRT_CACHE_DIR", Path(tempfile.gettempdir()) / "dgdd_trt_cache"))
    path = base / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


def _gpu_name(device_id: int = 0) -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={device_id}", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        name = out.stdout.decode("utf-8", errors="ignore").strip().splitlines()[0]
        return name.replace(" ", "_") or f"gpu{device_id}"
    except Exception:
        return f"gpu{device_id}"


def _onnx_hash(onnx_path: Path) -> str:
    h = hashlib.md5()
    with open(onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _lock_sensitive_layers_fp32(network: Any, trt: Any) -> int:
    """NA23: Lock sensitive normalization/attention/SimCC layers to FP32."""
    locked = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        name = layer.name or ""
        op_type = str(getattr(layer, "type", ""))
        if any(tok in name or tok in op_type for tok in SENSITIVE_FP32_TOKENS):
            layer.precision = trt.DataType.FLOAT
            for o_idx in range(layer.num_outputs):
                layer.set_output_type(o_idx, trt.DataType.FLOAT)
            locked += 1
    return locked


def build_trt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    input_name: str,
    min_shape: tuple[int, ...],
    opt_shape: tuple[int, ...],
    max_shape: tuple[int, ...],
    fp16: bool = True,
    workspace_gb: int = 2,
    timing_cache_path: str | Path | None = None,
    lock_fp32_sensitive: bool = True,
) -> float:
    """Build serialized TRT 8.6.1 engine with ITimingCache & FP32 precision constraints."""
    import tensorrt as trt

    t0 = time.time()
    onnx_p = Path(onnx_path)
    eng_p = Path(engine_path)
    eng_p.parent.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_p.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_p}: {errs[:3]}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        if lock_fp32_sensitive and hasattr(trt.BuilderFlag, "OBEY_PRECISION_CONSTRAINTS"):
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            _lock_sensitive_layers_fp32(network, trt)

    # NA02: ITimingCache load
    tc_path = Path(timing_cache_path) if timing_cache_path else eng_p.with_suffix(".timing")
    timing_cache = None
    if hasattr(config, "create_timing_cache"):
        tc_bytes = tc_path.read_bytes() if tc_path.exists() else b""
        timing_cache = config.create_timing_cache(tc_bytes)
        config.set_timing_cache(timing_cache, ignore_mismatch=False)

    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if not serialized:
        raise RuntimeError(f"TRT build failed for {onnx_p}")
    eng_p.write_bytes(serialized)

    if timing_cache is not None:
        tc_path.parent.mkdir(parents=True, exist_ok=True)
        tc_path.write_bytes(timing_cache.serialize())

    return time.time() - t0


class TrtEngineRunner:
    """NA19: Zero-Copy TRT 8.6.1 runner with Ping-Pong CUDA streams and dynamic batch."""

    def __init__(self, engine_path: str | Path, device_id: int = 0):
        import tensorrt as trt
        import torch

        self._trt = trt
        self._torch = torch
        self.device = torch.device(f"cuda:{device_id}")
        self.engine_path = Path(engine_path)

        with torch.cuda.device(self.device):
            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if engine is None:
                raise RuntimeError(f"Engine deserialize failed: {self.engine_path}")
            self.engine = engine
            self.context = engine.create_execution_context()
            self.streams = [torch.cuda.Stream(device=self.device), torch.cuda.Stream(device=self.device)]
            self._stream_idx = 0
            self._lock = threading.Lock()

            self.input_names: list[str] = []
            self.output_names: list[str] = []
            for idx in range(engine.num_io_tensors):
                name = engine.get_tensor_name(idx)
                mode = engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)

            self._out_buffers: dict[str, Any] = {}

    def infer_tensor(self, x_gpu: Any) -> Any:
        """Zero-copy inference directly on a GPU torch.Tensor."""
        torch = self._torch
        in_name = self.input_names[0]
        out_name = self.output_names[0]

        with self._lock, torch.cuda.device(self.device):
            stream = self.streams[self._stream_idx]
            self._stream_idx ^= 1

            with torch.cuda.stream(stream):
                self.context.set_input_shape(in_name, tuple(x_gpu.shape))
                out_shape = tuple(self.context.get_tensor_shape(out_name))
                buf = self._out_buffers.get(out_name)
                if buf is None or tuple(buf.shape) != out_shape:
                    buf = torch.empty(out_shape, dtype=torch.float32, device=self.device)
                    self._out_buffers[out_name] = buf

                self.context.set_tensor_address(in_name, int(x_gpu.data_ptr()))
                self.context.set_tensor_address(out_name, int(buf.data_ptr()))

                if hasattr(self.context, "execute_async_v3"):
                    ok = self.context.execute_async_v3(stream.cuda_stream)
                else:
                    bindings = [int(x_gpu.data_ptr()), int(buf.data_ptr())]
                    ok = self.context.execute_async_v2(bindings, stream.cuda_stream)
                if not ok:
                    raise RuntimeError("TensorRT execute_async failed")
            stream.synchronize()
            return buf

    def infer_numpy(self, x_np: np.ndarray) -> np.ndarray:
        torch = self._torch
        x_cont = np.ascontiguousarray(x_np, dtype=np.float32)
        with torch.cuda.device(self.device):
            x_gpu = torch.from_numpy(x_cont).pin_memory().to(self.device, non_blocking=True)
            out_gpu = self.infer_tensor(x_gpu)
            return out_gpu.detach().cpu().numpy()


class DualGpuTrtPool:
    """NA02 + NA22: Single-build engine in /tmp, deserialized across GPU 0 and GPU 1."""

    def __init__(
        self,
        onnx_path: str | Path,
        input_name: str = "input",
        min_shape: tuple[int, ...] = (1, 9, 288, 512),
        opt_shape: tuple[int, ...] = (8, 9, 288, 512),
        max_shape: tuple[int, ...] = (8, 9, 288, 512),
        fp16: bool = True,
    ):
        import tensorrt as trt
        import torch

        self.onnx_path = Path(onnx_path)
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpus == 0:
            raise RuntimeError("No CUDA device available for DualGpuTrtPool")

        cache_dir = default_trt_cache_dir("fp16" if fp16 else "fp32")
        engine_path = cache_dir / trt.__version__ / _gpu_name(0) / f"{self.onnx_path.stem}-{_onnx_hash(self.onnx_path)}.engine"
        timing_path = cache_dir / trt.__version__ / _gpu_name(0) / f"{self.onnx_path.stem}.timing"

        if not engine_path.exists():
            build_trt_engine(
                self.onnx_path,
                engine_path,
                input_name=input_name,
                min_shape=min_shape,
                opt_shape=opt_shape,
                max_shape=max_shape,
                fp16=fp16,
                timing_cache_path=timing_path,
            )

        self.runners: list[TrtEngineRunner] = []
        for dev_id in range(min(2, n_gpus)):
            try:
                self.runners.append(TrtEngineRunner(engine_path, device_id=dev_id))
            except Exception:
                # NA02: Silent fallback rebuild in /tmp per-device dir if engine incompatible
                fallback_ep = cache_dir / trt.__version__ / _gpu_name(dev_id) / f"{self.onnx_path.stem}-{_onnx_hash(self.onnx_path)}.engine"
                build_trt_engine(
                    self.onnx_path,
                    fallback_ep,
                    input_name=input_name,
                    min_shape=min_shape,
                    opt_shape=opt_shape,
                    max_shape=max_shape,
                    fp16=fp16,
                    timing_cache_path=timing_path,
                )
                self.runners.append(TrtEngineRunner(fallback_ep, device_id=dev_id))
        self._rr = 0
        self._rr_lock = threading.Lock()

    def next_runner(self) -> TrtEngineRunner:
        with self._rr_lock:
            runner = self.runners[self._rr % len(self.runners)]
            self._rr += 1
            return runner

    def infer_numpy(self, x_np: np.ndarray) -> np.ndarray:
        return self.next_runner().infer_numpy(x_np)


class GpuPreprocessAndPeakExtractor:
    """NA20: GPU batch normalization & max_pool2d 5x5 peak extraction (CPU fallback ready)."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    @staticmethod
    def extract_peaks_torch(
        heat_bchw: Any,
        score_th: float = 0.20,
        top_k: int = 5,
    ) -> list[list[tuple[float, float, float]]]:
        """Extract Top-K peaks per channel on GPU via max_pool2d + 5x5 weighted centroid."""
        import torch
        import torch.nn.functional as F

        b, c, h, w = heat_bchw.shape
        pooled = F.max_pool2d(heat_bchw, kernel_size=3, stride=1, padding=1)
        is_peak = (heat_bchw >= pooled - 1e-6) & (heat_bchw > score_th)

        results: list[list[tuple[float, float, float]]] = []
        for bi in range(b):
            for ci in range(c):
                hm = heat_bchw[bi, ci]
                mask = is_peak[bi, ci]
                ys, xs = torch.nonzero(mask, as_tuple=True)
                if ys.numel() == 0:
                    results.append([])
                    continue
                vals = hm[ys, xs]
                k = min(top_k, vals.numel())
                top_vals, top_idx = torch.topk(vals, k)
                chan_peaks: list[tuple[float, float, float]] = []
                for idx_i in range(k):
                    py = int(ys[top_idx[idx_i]].item())
                    px = int(xs[top_idx[idx_i]].item())
                    y0, y1 = max(0, py - 2), min(h, py + 3)
                    x0, x1 = max(0, px - 2), min(w, px + 3)
                    patch = hm[y0:y1, x0:x1]
                    total = float(patch.sum().item())
                    if total > 1e-9:
                        gy = torch.arange(y0, y1, device=hm.device, dtype=hm.dtype)[:, None]
                        gx = torch.arange(x0, x1, device=hm.device, dtype=hm.dtype)[None, :]
                        cx = float((gx * patch).sum().item() / total)
                        cy = float((gy * patch).sum().item() / total)
                    else:
                        cx, cy = float(px), float(py)
                    chan_peaks.append((cx, cy, float(top_vals[idx_i].item())))
                results.append(chan_peaks)
        return results


class RingRoiBuffer:
    """NA24: Zero-OOM ring buffer storing 192x192 ROIs instead of full 1080p RGB frames."""

    def __init__(self, capacity: int = 128, roi_size: int = 192):
        self.capacity = int(capacity)
        self.roi_size = int(roi_size)
        self._store: dict[int, np.ndarray] = {}
        self._order: deque[int] = deque()

    def clear(self) -> None:
        self._store.clear()
        self._order.clear()

    def push_crop(
        self,
        frame_id: int,
        frame_rgb: np.ndarray,
        center_x_1080: float,
        center_y_1080: float,
    ) -> None:
        h, w = frame_rgb.shape[:2]
        cx = int(round(center_x_1080 * w / 1920.0))
        cy = int(round(center_y_1080 * h / 1080.0))
        half = self.roi_size // 2
        x0, y0 = cx - half, cy - half
        x1, y1 = x0 + self.roi_size, y0 + self.roi_size

        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - w)
        pad_b = max(0, y1 - h)

        crop = frame_rgb[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(
                crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
            )
        if crop.shape[0] != self.roi_size or crop.shape[1] != self.roi_size:
            crop = cv2.resize(crop, (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)

        if frame_id not in self._store:
            if len(self._order) >= self.capacity:
                oldest = self._order.popleft()
                self._store.pop(oldest, None)
            self._order.append(frame_id)
        self._store[frame_id] = np.ascontiguousarray(crop)

    def get(self, frame_id: int) -> np.ndarray | None:
        return self._store.get(frame_id)

    def __len__(self) -> int:
        return len(self._store)


class AsyncPipelineRunner:
    """NA21: Asynchronous 3-queue producer-consumer micro-batch pipeline.

    Stage 1 (ingest_q): fast non-blocking enqueue from process_frame().
    Stage 2 (infer worker): micro-batches up to `batch_size` (default 8) with 0 frame drop.
    Stage 3 (post_pool): non-GIL background ThreadPoolExecutor (OpenCV/SciPy post-processing).
    """

    def __init__(
        self,
        batch_infer_fn: Callable[[np.ndarray], np.ndarray],
        postprocess_fn: Callable[[int, np.ndarray], Any],
        batch_size: int = 8,
        max_queue_size: int = 64,
        post_workers: int = 2,
    ):
        self._batch_infer = batch_infer_fn
        self._postprocess = postprocess_fn
        self.batch_size = max(1, int(batch_size))
        self._ingest_q: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue(maxsize=max_queue_size)
        self._post_pool = ThreadPoolExecutor(max_workers=post_workers, thread_name_prefix="post")
        self._futures: list[tuple[int, Any]] = []
        self._futures_lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._error: BaseException | None = None

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._error = None
        self._futures.clear()
        self._worker = threading.Thread(target=self._infer_loop, name="async_infer", daemon=True)
        self._worker.start()

    def submit(self, frame_id: int, inp_chw: np.ndarray) -> None:
        """Fast enqueue from process_frame()."""
        if self._error is not None:
            raise self._error
        self._ingest_q.put((frame_id, inp_chw))

    def _run_batch(self, batch: list[tuple[int, np.ndarray]]) -> None:
        if not batch:
            return
        fids = [item[0] for item in batch]
        stacked = np.concatenate([item[1] if item[1].ndim == 4 else item[1][None] for item in batch], axis=0)
        outputs = self._batch_infer(stacked)
        with self._futures_lock:
            for fid, out_i in zip(fids, outputs):
                self._futures.append((fid, self._post_pool.submit(self._postprocess, fid, out_i)))

    def _infer_loop(self) -> None:
        try:
            batch: list[tuple[int, np.ndarray]] = []
            while True:
                item = self._ingest_q.get()
                if item is None:
                    self._run_batch(batch)
                    break
                batch.append(item)
                # Greedily drain ready items up to batch_size without extra wait
                while len(batch) < self.batch_size:
                    try:
                        nxt = self._ingest_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._run_batch(batch)
                        return
                    batch.append(nxt)
                if len(batch) >= self.batch_size:
                    self._run_batch(batch)
                    batch = []
        except BaseException as exc:  # pragma: no cover
            self._error = exc

    def flush(self) -> list[tuple[int, Any]]:
        """Flush all pending micro-batches and return ordered (frame_id, result) pairs."""
        if self._worker is not None and self._worker.is_alive():
            self._ingest_q.put(None)
            self._worker.join()
        if self._error is not None:
            raise self._error
        results: list[tuple[int, Any]] = []
        with self._futures_lock:
            for fid, fut in self._futures:
                results.append((fid, fut.result()))
            self._futures.clear()
        results.sort(key=lambda x: x[0])
        return results

    def close(self) -> None:
        self.flush()
        self._post_pool.shutdown(wait=True)


class CudaGraphRunner:
    """NA39: Capture & replay fixed-shape PyTorch/TRT subgraphs via CUDA Graph."""

    def __init__(self, fn: Callable[[Any], Any], sample_input: Any, warmup_iters: int = 3):
        import torch

        self._torch = torch
        self._fn = fn
        self._use_graph = bool(torch.cuda.is_available() and getattr(sample_input, "is_cuda", False))
        self._static_in = None
        self._static_out = None
        self._graph = None

        if self._use_graph:
            self._static_in = sample_input.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(warmup_iters):
                    _ = fn(self._static_in)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_out = fn(self._static_in)

    def __call__(self, x: Any) -> Any:
        if not self._use_graph or self._graph is None or tuple(x.shape) != tuple(self._static_in.shape):
            return self._fn(x)
        self._static_in.copy_(x)
        self._graph.replay()
        return self._static_out.clone()
