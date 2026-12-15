"""Compare saved replay events against the project's pixel/time annotations."""
import argparse
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from .library import Library
from .runtime import DEFAULT_STORE, ROOT


def measures(replay, truth):
    events = replay["events"]
    cost = np.full((len(events), len(truth)), 10000.)
    for i, event in enumerate(events):
        for j, gt in enumerate(truth):
            dt = abs(event["frame"]-gt["frame_id"])
            px = np.hypot(event["u"]-gt["x"], event["v"]-gt["y"])
            if dt <= 1 and px <= 50:
                cost[i, j] = px/50 + dt
    ii, jj = linear_sum_assignment(cost)
    hits = int(sum(cost[ii,jj] < 10000))
    samples = replay["samples"]
    visible = [s for s in samples if s.get("display") is not None]
    return dict(frames=len(samples), observed=sum(p["u"] is not None for p in samples),
                estimated=sum(p["z"] is not None for p in samples), flights=len(replay["segments"]),
                display_frames=len(visible),
                display_bridges=sum(p["display"]["kind"] == "bridge" for p in visible),
                display_pose_frames=sum(any(any(a["joints3d"]) for a in p.get("display_players", []))
                                        for p in samples),
                candidates=len(events), valid_reference_events=len(truth), hits=hits,
                pose_2d_frames=sum(any(any(a["joints2d"]) for a in p["players"]) for p in samples),
                pose_3d_frames=sum(any(any(a["joints3d"]) for a in p["players"]) for p in samples))


def table_coverage():
    """Repeat the fixed-frame calibration check in DESIGN.md, without labels."""
    import av
    from .geometry import calibrate, CalibrationError

    directory = ROOT / "participant/pingpang/public_data"
    videos = json.loads((directory / "manifest.json").read_text("utf-8"))["videos"]
    results = {}
    for video in videos:
        frames = []
        with av.open(str(directory / video["path"])) as reader:
            for i, frame in enumerate(reader.decode(video=0)):
                if i in (8, 20, 35, 49, 62):
                    frames.append(frame.to_ndarray(format="bgr24"))
                if i == 62:
                    break
        try:
            camera = calibrate(frames)
            results[video["video_id"]] = camera.corners.round(1).tolist()
        except CalibrationError:
            results[video["video_id"]] = None
    return dict(videos=len(results), calibrated=sum(p is not None for p in results.values()),
                corners=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?")
    parser.add_argument("public_id", nargs="?")
    parser.add_argument("--tables", action="store_true", help="检查公开片段的球台四角输出率")
    parser.add_argument("--store", default=DEFAULT_STORE)
    args = parser.parse_args()
    if args.tables:
        print(json.dumps(table_coverage()))
        raise SystemExit
    if not args.session or not args.public_id:
        parser.error("请提供回放编号和公开视频编号，或使用 --tables 检查球台标定。")
    labels = ROOT / "participant/pingpang/public_data/gt_public.jsonl"
    truth = [row for row in map(json.loads, labels.read_text("utf-8").splitlines())
             if row["video_id"] == args.public_id and row["valid"]]
    replay = Library(args.store).load(args.session)["replay"]
    print(json.dumps(measures(replay, truth), indent=2))
