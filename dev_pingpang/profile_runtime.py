"""NA03: End-to-end staged profiling (prepare / decode / infer / finish) + VRAM peak baseline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "participant" / "pingpang"))
from participant.ball_detector import BallDetector, IN_H, IN_W  # noqa: E402
from participant.table_detector import TableDetector  # noqa: E402


def profile_public_videos(max_videos: int = 3) -> dict:
    pub_dir = ROOT / "participant" / "pingpang" / "public_data"
    manifest = json.loads((pub_dir / "manifest.json").read_text(encoding="utf-8"))
    videos = manifest["videos"][:max_videos]

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]

    t0 = time.perf_counter()
    ball_sess = ort.InferenceSession(
        str(ROOT / "participant" / "pingpang" / "participant" / "weights" / "ball.onnx"),
        providers=providers,
    )
    table_sess = ort.InferenceSession(
        str(ROOT / "participant" / "pingpang" / "participant" / "weights" / "table.onnx"),
        providers=providers,
    )
    det = BallDetector(lambda x: ball_sess.run(None, {"input": x})[0], "ball.onnx")
    tab = TableDetector(lambda x: table_sess.run(None, {"input": x})[0])
    # Warmup
    dummy = np.zeros((288, 512, 3), dtype=np.uint8)
    det.infer_candidates(det.build_input(dummy))
    tab.detect(tab.prepare(dummy))
    prepare_sec = time.perf_counter() - t0

    decode_sec = 0.0
    infer_sec = 0.0
    total_frames = 0

    for v in videos:
        det.reset()
        cap = cv2.VideoCapture(str(pub_dir / v["path"]))
        fid = 0
        while True:
            td = time.perf_counter()
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            decode_sec += time.perf_counter() - td

            ti = time.perf_counter()
            inp = det.build_input(rgb)
            det.infer_candidates(inp)
            if fid % 10 == 0:
                tab.detect(tab.prepare(rgb))
            infer_sec += time.perf_counter() - ti
            fid += 1
            total_frames += 1
        cap.release()

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    report = {
        "schema": "dgdd_na03_profile_baseline_v1",
        "device": device_name,
        "providers": ball_sess.get_providers(),
        "videos_profiled": len(videos),
        "total_frames": total_frames,
        "timing_sec": {
            "prepare_sec": round(prepare_sec, 4),
            "decode_sec": round(decode_sec, 4),
            "infer_sec": round(infer_sec, 4),
            "ms_per_frame_infer": round(1000.0 * infer_sec / max(1, total_frames), 3),
            "fps_infer": round(total_frames / max(1e-6, infer_sec), 2),
        },
        "torch_peak_vram_mb": vram_mb,
    }
    out_path = ROOT / "dev_pingpang" / "profile_baseline.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-videos", type=int, default=3)
    args = parser.parse_args()
    profile_public_videos(max_videos=args.max_videos)
