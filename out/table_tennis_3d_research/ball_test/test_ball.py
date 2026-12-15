"""Run the repository ball network on four labeled videos. Execute from any directory."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path[:0] = [str(ROOT / "out/pydeps"), str(ROOT / "participant/pingpang")]

import av
import cv2
import onnxruntime as ort
from participant.ball_detector import BallDetector
from participant.event_logic import vote_trajectory

DATA = ROOT / "pp_train_data"
WEIGHTS = ROOT / "participant/pingpang/participant/weights/ball.onnx"
CLIPS = ["03_002", "11_002", "20_002", "24_002"]


def infer_clip(detector, video_path):
    detector.reset()
    observations = defaultdict(list)
    middle = {}
    times = []

    def evaluate(fid, inp):
        for ch, candidates in enumerate(detector.infer_candidates(inp)):
            target = fid - 2 + ch
            observations[target].append((ch, candidates))
            if ch == 1:
                eligible = [p for p in candidates if p[2] > .55]
                if eligible:
                    middle[target] = max(eligible, key=lambda p: p[3])[:3]

    with av.open(str(video_path)) as reader:
        for fid, frame in enumerate(reader.decode(video=0)):
            times.append(float(frame.pts * frame.time_base))
            evaluate(fid, detector.build_input(frame.to_ndarray(format="rgb24")))
    for extra in range(2):
        evaluate(len(times) + extra, detector.build_flush_input())
    voted = {p.frame_id: (p.x, p.y, p.confidence)
             for p in vote_trajectory(observations, len(times))}
    return times, middle, voted


def center(frame):
    boxes = [b for a in frame["annotations"] if a["label"] == "ball" for b in a["bbox_xyxy"]]
    if len(boxes) == 1:
        x1, y1, x2, y2 = boxes[0]
        return [(x1 + x2) / 2, (y1 + y2) / 2]
    return None


def evaluate_clip(doc, times, middle, voted):
    width, height = doc["frame_width"], doc["frame_height"]
    assert len(times) == doc["num_frames"] == len(doc["frames"])
    assert all(b > a for a, b in zip(times, times[1:]))
    rows = []
    for idx, frame in enumerate(doc["frames"]):
        assert idx == frame["frame_id"]
        row = {"video": doc["video_id"], "frame": idx, "time_s": times[idx],
               "width": width, "height": height, "gt": center(frame)}
        for key, tracker in [("middle", middle), ("vote", voted)]:
            if idx in tracker:
                x, y, score = tracker[idx]
                row[key] = [x * width / 1920, y * height / 1080, score]
            else:
                row[key] = None
        rows.append(row)
    return rows


def error_720(row, pred):
    delta = np.subtract(row[pred][:2], row["gt"])
    return float(np.linalg.norm(delta * 720 / row["height"]))


def measures(rows, key):
    visible = [r for r in rows if r["gt"] is not None]
    matched = [r for r in visible if r[key] is not None]
    errors = [error_720(r, key) for r in matched]
    # A missing annotation or clip boundary ends a sequence of evaluated misses.
    runs = defaultdict(list)
    previous, run_length = None, 0
    for r in rows:
        if previous != r["video"]:
            run_length = 0
        previous = r["video"]
        run_length = run_length + 1 if r["gt"] is not None and r[key] is None else 0
        runs[r["video"]].append(run_length)
    return {"frames": len(rows), "labeled": len(visible), "found_on_labeled": len(matched),
            "hit5_720": sum(e <= 5 for e in errors), "hit10_720": sum(e <= 10 for e in errors),
            "p50_error_720_detected": float(np.median(errors)) if errors else None,
            "p90_error_720_detected": float(np.percentile(errors, 90)) if errors else None,
            "unlabeled_with_prediction": sum(r["gt"] is None and r[key] is not None for r in rows),
            "longest_labeled_miss_run": max(max(counts) for counts in runs.values())}


def draw_examples(rows):
    # Three representative frames chosen by explicit, reproducible rules.
    correct = [r for r in rows if r["gt"] and r["vote"] and error_720(r, "vote") <= 5]
    misses = [r for r in rows if r["gt"] and not r["vote"]]
    located = [r for r in rows if r["gt"] and r["vote"]]
    examples = [("Within 5 px", correct[len(correct) // 2]),
                ("Largest disagreement", max(located, key=lambda r: error_720(r, "vote")))]
    if misses:
        examples.append(("Missing detection", misses[len(misses) // 2]))
    panels = []
    for title, r in examples:
        group, clip = r["video"].split("_")
        with av.open(str(DATA / f"rallies_videos/{group}/{clip}.mp4")) as reader:
            img = next(f.to_ndarray(format="bgr24") for i, f in enumerate(reader.decode(video=0))
                       if i == r["frame"])
        # Retain the game frame and add a magnified crop centered on the annotation.
        w, h = r["width"], r["height"]
        gx, gy = [int(round(q)) for q in r["gt"]]
        crop_side = int(round(110 * h / 720))
        left = min(max(gx - crop_side // 2, 0), w - crop_side)
        top = min(max(gy - crop_side // 2, 0), h - crop_side)
        detail = cv2.resize(img[top:top + crop_side, left:left + crop_side], (170, 170))
        canvas = cv2.resize(img, (560, 315))
        for label, color in (("gt", (0, 230, 245)), ("vote", (240, 80, 230))):
            if r[label] is None:
                continue
            x, y = r[label][:2]
            xy = (int(round(x * 560 / w)), int(round(y * 315 / h)))
            zd = (int(round((x-left)*170/crop_side)), int(round((y-top)*170/crop_side)))
            if label == "gt":
                cv2.circle(canvas, xy, 7, color, 1, cv2.LINE_AA)
                cv2.circle(detail, zd, 11, color, 2, cv2.LINE_AA)
            else:
                cv2.drawMarker(canvas, xy, color, cv2.MARKER_CROSS, 12, 1)
                cv2.drawMarker(detail, zd, color, cv2.MARKER_CROSS, 18, 2)
        panel = np.full((375, 738, 3), 25, np.uint8)
        panel[40:355, :560] = canvas
        panel[100:270, 564:734] = detail
        suffix = f' | {error_720(r, "vote"):.1f} px @720h' if r["vote"] else ""
        cv2.putText(panel, f'{title} | {r["video"]}, frame {r["frame"]}{suffix}', (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .67, (248, 248, 248), 1, cv2.LINE_AA)
        panels.append(panel)
    legend = np.full((39, 738, 3), 25, np.uint8)
    cv2.putText(legend, "Yellow ring: box center     Magenta cross: detector     Right: zoom at label",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (248, 248, 248), 1, cv2.LINE_AA)
    encoded, data = cv2.imencode(".jpg", np.vstack(panels + [legend]),
                                 [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert encoded
    (OUT / "examples.jpg").write_bytes(data.tobytes())


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(WEIGHTS), opts, providers=["CPUExecutionProvider"])
    detector = BallDetector(lambda x: session.run(None, {"input": x})[0], WEIGHTS)
    all_rows, report = [], {"weight_sha256": sha256(WEIGHTS.read_bytes()).hexdigest(),
                            "onnxruntime": ort.__version__, "provider": session.get_providers()[0],
                            "pyav": av.__version__, "opencv": cv2.__version__, "videos": {}}
    for video in CLIPS:
        group, clip = video.split("_")
        doc = json.loads((DATA / f"annotations/{group}/{clip}.json").read_text(encoding="utf-8"))
        times, middle, vote = infer_clip(detector, DATA / doc["video_path"])
        rows = evaluate_clip(doc, times, middle, vote)
        report["videos"][video] = {k: measures(rows, k) for k in ("middle", "vote")}
        all_rows.extend(rows)
        print(video, report["videos"][video]["vote"], flush=True)
    report["all"] = {k: measures(all_rows, k) for k in ("middle", "vote")}
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    draw_examples(all_rows)
    print(report["all"])


if __name__ == "__main__":
    main()
