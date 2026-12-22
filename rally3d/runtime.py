"""Paths shared by the command line, replay service and source-video catalog."""
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import sysconfig

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DEFAULT_STORE = ROOT / "out" / "rally3d"


def device_mode():
    mode = os.environ.get("RALLY3D_DEVICE", "auto").strip().lower()
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("RALLY3D_DEVICE 应为 auto、cpu 或 cuda。")
    return mode


def use_local_runtime():
    # The optional Windows CUDA wheel also contains the CPU provider. Load it
    # before the CPU-only wheel, but never mix two imported ORT installations.
    local = ROOT / "out" / "pydeps"
    if sys.version_info[:2] == (3, 12):
        if local.is_dir() and str(local) not in sys.path:
            sys.path.append(str(local))
        gpu = ROOT / "out" / "pydeps_gpu"
        if (sysconfig.get_platform() == "win-amd64" and sys.implementation.name == "cpython"
                and "onnxruntime" not in sys.modules and str(gpu) not in sys.path
                and (device_mode() != "cpu" or find_spec("onnxruntime") is None)
                and (gpu / "onnxruntime/capi/onnxruntime_providers_cuda.dll").is_file()
                and any("Tag: cp312-cp312-win_amd64" in wheel.read_text(encoding="utf-8")
                        for wheel in gpu.glob("onnxruntime_gpu-*.dist-info/WHEEL"))):
            sys.path.insert(0, str(gpu))
    missing = [p for p in ("av", "cv2", "numpy", "onnxruntime", "scipy") if find_spec(p) is None]
    if missing:
        raise RuntimeError("当前 Python 缺少 " + ", ".join(missing)
                           + "。请使用项目启动脚本，或执行 python -m pip install -r rally3d/requirements.txt。")
