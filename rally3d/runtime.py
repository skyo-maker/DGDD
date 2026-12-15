"""Paths shared by the command line, replay service and source-video catalog."""
from importlib.util import find_spec
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DEFAULT_STORE = ROOT / "out" / "rally3d"


def use_local_runtime():
    # The preliminary project ships compatible CPU wheels for its Python 3.12 environment.
    # Prefer a user's normal installation. Native wheels must match the interpreter ABI.
    local = ROOT / "out" / "pydeps"
    if sys.version_info[:2] == (3, 12) and local.is_dir():
        sys.path.append(str(local))
    missing = [p for p in ("av", "cv2", "numpy", "onnxruntime", "scipy") if find_spec(p) is None]
    if missing:
        raise RuntimeError("当前 Python 缺少 " + ", ".join(missing)
                           + "。请使用项目启动脚本，或执行 python -m pip install -r rally3d/requirements.txt。")
