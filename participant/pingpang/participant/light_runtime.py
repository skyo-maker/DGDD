"""NB25: Native PyTorch / NumPy lightweight runtime wrapper (avoids TRT dynamic-shape overhead)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import time

import numpy as np
import torch


@dataclass(frozen=True)
class RuntimeStats:
    device: str
    elapsed_ms: float
    calls: int


class LightModelRunner:
    """Native PyTorch/NumPy execution wrapper for variable-length temporal/event models."""

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        prefer_cuda: bool = False,
        cpu_threads: int = 2,
    ):
        self.prefer_cuda = bool(prefer_cuda)
        if self.prefer_cuda and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            if cpu_threads > 0:
                try:
                    torch.set_num_threads(int(cpu_threads))
                except RuntimeError:
                    pass
        self.model = model.to(self.device).eval() if model is not None else None
        self.total_ms = 0.0
        self.calls = 0

    @property
    def available(self) -> bool:
        return self.model is not None

    @torch.inference_mode()
    def run_tensors(self, *arrays: np.ndarray, **kwargs: Any) -> Any:
        if self.model is None:
            raise RuntimeError("LightModelRunner has no attached module.")
        t0 = time.perf_counter()
        tensors = [torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in arrays]
        out = self.model(*tensors, **kwargs)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_ms += dt_ms
        self.calls += 1
        return out

    def measure_fn(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
        t0 = time.perf_counter()
        res = fn(*args, **kwargs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_ms += dt_ms
        self.calls += 1
        return res, dt_ms

    def stats(self) -> RuntimeStats:
        return RuntimeStats(device=str(self.device), elapsed_ms=self.total_ms, calls=self.calls)
