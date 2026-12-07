"""Package only approved pingpang participant runtime files for review.

Enforces NA01 engineering gates:
- All text/code files are normalized to LF (no CRLF) inside the archive.
- Generates and verifies SHA-256 checksums for model weights.
- Runs participant/pingpang/integrity.py --verify before sealing the archive.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PINGPANG_ROOT = ROOT / "participant" / "pingpang"
BASE = Path("participant/pingpang/participant")

CORE_FILES = [
    BASE / "__init__.py",
    BASE / "ball_detector.py",
    BASE / "event_logic.py",
    BASE / "table_detector.py",
    BASE / "local_vision_ops.py",
    BASE / "trt_runtime.py",
    BASE / "solution.py",
    BASE / "configs" / "inference.json",
]
WEIGHT_FILES = [
    BASE / "weights" / "ball.onnx",
    BASE / "weights" / "table.onnx",
]
TEXT_SUFFIXES = {".py", ".sh", ".json", ".md", ".txt", ".yml", ".yaml"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_lf(path: Path) -> bytes:
    raw = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        return raw.replace(b"\r\n", b"\n")
    return raw


def verify_integrity_gate() -> None:
    integrity_script = PINGPANG_ROOT / "integrity.py"
    if not integrity_script.is_file():
        raise FileNotFoundError(integrity_script)
    res = subprocess.run(
        [sys.executable, str(integrity_script), "--verify"],
        cwd=str(PINGPANG_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"integrity.py --verify failed (exit {res.returncode}):\n{res.stdout}\n{res.stderr}"
        )


def build_package(verify_integrity: bool = True) -> Path:
    if verify_integrity:
        verify_integrity_gate()

    files = CORE_FILES + WEIGHT_FILES
    out = ROOT / "out" / "pingpang_v2_runtime_overlay.zip"
    out.parent.mkdir(exist_ok=True)

    weight_hashes: dict[str, str] = {}
    payloads: dict[str, bytes] = {}
    for relative in files:
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        data = normalize_lf(source)
        arcname = relative.as_posix()
        payloads[arcname] = data
        if relative in WEIGHT_FILES:
            weight_hashes[arcname] = sha256_bytes(data)

    manifest_arcname = (BASE / "configs" / "weights_sha256.json").as_posix()
    manifest_bytes = (
        json.dumps({"weights": weight_hashes}, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    payloads[manifest_arcname] = manifest_bytes

    with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for arcname in sorted(payloads):
            z.writestr(arcname, payloads[arcname])

    with ZipFile(out) as z:
        actual = sorted(z.namelist())
        expected = sorted(payloads.keys())
        assert actual == expected, (actual, expected)
        for arcname, expected_bytes in payloads.items():
            archived = z.read(arcname)
            assert archived == expected_bytes, f"Mismatch for {arcname}"
            if Path(arcname).suffix.lower() in TEXT_SUFFIXES:
                assert b"\r\n" not in archived, f"CRLF detected in {arcname}"

    print(out)
    print(f"{out.stat().st_size} bytes; {len(payloads)} runtime files (LF + SHA-256 verified)")
    return out


if __name__ == "__main__":
    skip_integrity = "--skip-integrity" in sys.argv
    build_package(verify_integrity=not skip_integrity)
