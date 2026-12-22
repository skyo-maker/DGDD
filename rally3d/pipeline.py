"""Local video → pixel evidence → shot calibration → contact-constrained replay."""
import json
from pathlib import Path

import av
import cv2
import numpy as np

from .geometry import CalibrationError, calibrate, reconstruct
from .geometry.camera import Camera, fit_camera
from .geometry.presentation import present_ball
from .inference import CUDA, backend
from .tracking import BallTracker, detect_bounces, read_annotations
from .video import ShotRegistration, check_source, frame_rgb, input_path, source_record
from .watch import analyze_watch


def noop(progress, message):
    pass


def extract(path, annotations=None, players=True, report=noop):
    """Keep sufficient evidence to refit without running neural networks again."""
    path = input_path(path)
    cv2.setNumThreads(2)
    if players or not annotations:
        provider, detail = backend()
        if provider == CUDA:
            report(.01, f"正在初始化 CUDA 模型 · {detail}（首次使用可能需要编译）")
        else:
            report(.01, f"正在初始化 CPU 模型 · {detail}")
    poses = None
    if players:
        from .players import PeopleTracker
        poses = PeopleTracker()
    state = dict(source=source_record(path), frames=[], shots=[], people_enabled=players,
                 ball_source="annotation" if annotations else "detector")
    with av.open(str(path)) as reader:
        if not reader.streams.video:
            raise ValueError("文件中没有可解码的视频轨道。")
        stream = reader.streams.video[0]
        fps = float(stream.average_rate or 25)
        fps = fps if 0 < fps < 1000 else 25.
        registration = ShotRegistration()
        times, balls, annotation_people = [], [], None
        tracker, clock_origin = None, None
        for i, frame in enumerate(reader.decode(stream)):
            rgb = frame.to_ndarray(format="rgb24")
            height, width = rgb.shape[:2]
            if i == 0:
                state.update(width=width, height=height, fps=fps, timing_fallback=False,
                             time_base=[frame.time_base.numerator, frame.time_base.denominator]
                             if frame.time_base is not None else None)
                if annotations:
                    count = json.loads(Path(annotations).read_text("utf-8-sig"))["num_frames"]
                    balls, annotation_people = read_annotations(annotations, width, height, count)
            elif (state["width"], state["height"]) != (width, height):
                raise ValueError("视频中途改变了分辨率，请按机位分割后处理。")
            pts = frame.pts
            timestamp = float(pts * frame.time_base) if pts is not None else None
            if timestamp is not None and clock_origin is None:
                clock_origin = timestamp - i / fps
            t = timestamp - clock_origin if timestamp is not None else None
            if t is None or (times and t <= times[-1]):
                t = times[-1] + 1/fps if times else 0.
                state["timing_fallback"] = True
            new_shot, warp = registration.update(rgb)
            if new_shot:
                if poses is not None:
                    poses.reset_tracks()
                if tracker is not None:
                    balls.extend(tracker.finish(times[state["shots"][-1]["start"]:]))
                    tracker.reset_shot()
                state["shots"].append({"start": i})
                if not annotations and tracker is None:
                    tracker = BallTracker()
            times.append(t)
            if tracker is not None:
                tracker.add(rgb)
            if annotation_people is not None and i >= len(annotation_people):
                raise ValueError("标注帧数小于实际视频帧数。")
            boxes = annotation_people[i] if annotation_people is not None else None
            people = poses.observe(rgb, i, boxes=boxes) if poses is not None else []
            state["frames"].append(dict(t=round(t, 8), pts=pts, shot=len(state["shots"])-1,
                                        warp=warp[:2].round(7).tolist(), people=people))
            if i % 5 == 0:
                device = ""
                if tracker is not None:
                    device = " · 球检测 " + ("CUDA" if tracker.model.provider == CUDA else "CPU")
                report(.02 + .73 * min(.99, (i+1)/(stream.frames or max(100, i+100))),
                       f"正在提取第 {i+1} 帧的球与场景观测{device}")
        if not times:
            raise ValueError("视频未解码出任何画面。")
        if tracker is not None:
            balls.extend(tracker.finish(times[state["shots"][-1]["start"]:]))
        if len(balls) != len(times):
            raise ValueError("标注帧数与实际视频帧数不符。")
    for row, ball in zip(state["frames"], balls):
        row["ball"] = ball
    return state


def _matrix(row):
    return np.vstack([row["warp"], [0., 0., 1.]])


def _transform(xy, matrix):
    xy = np.asarray(xy)
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def _calibrate_shot(path, rows, start, stop, focus=None):
    # Include mid-rally frames: the server may stand still across a corner
    # throughout the opening second. All samples share the same reference.
    if focus is None:
        indices = np.unique(np.linspace(start, min(stop-1, start+105), min(7, stop-start)).astype(int))
    else:
        # Stay close to the clear frame selected by the viewer.
        indices = [j for j in (focus-2, focus, focus+2) if start <= j < stop]
    images = []
    for i in indices:
        row = rows[i]
        rgb = frame_rgb(path, row["pts"], int(i))
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        aligned = cv2.warpAffine(bgr, np.asarray(row["warp"]), (w, h),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        images.append(aligned)
    return calibrate(images)


def apply_edits(state, corners=None, corner_frame=0, edits=(), contact_edits=(), auto_corner_frame=None):
    frames = state["frames"]
    w, h = state["width"], state["height"]

    def point(u, v):
        if not (np.isfinite([u, v]).all() and 0 <= u < w and 0 <= v < h):
            raise ValueError("修正点必须位于当前原始画面内。")
        return [float(u), float(v)]

    def at(index):
        if type(index) is not int or not 0 <= index < len(frames):
            raise ValueError("修正帧号越界。")
        return frames[index]

    if auto_corner_frame is not None:
        if corners is not None:
            raise ValueError("请在自动识别和手工台角中选择一种方式。")
        index = at(auto_corner_frame)["shot"]
        shots = state["shots"]
        shot = shots[index]
        stop = shots[index+1]["start"] if index+1 < len(shots) else len(frames)
        camera = _calibrate_shot(check_source(state["source"]), frames,
                                 shot["start"], stop, focus=auto_corner_frame)
        shot["camera"] = camera.to_dict()
        shot.pop("error", None)
    elif corners is not None:
        row = at(corner_frame)
        coords = np.asarray(corners, dtype=float)
        if coords.shape != (4, 2):
            raise ValueError("请按顺序选满四个球台角点。")
        reference = _transform([point(*xy) for xy in coords], np.linalg.inv(_matrix(row)))
        camera = fit_camera(w, h, reference)
        shot = state["shots"][row["shot"]]
        shot["camera"] = camera.to_dict()
        shot.pop("error", None)
    for edit in edits:
        row = at(edit["frame"])
        if edit.get("remove"):
            row["ball"] = None
        else:
            u, v = point(edit["u"], edit["v"])
            row["ball"] = {"x": u, "y": v, "source": "manual", "confidence": 1.}
    for change in contact_edits:
        row = at(change["frame"])
        row["contact_edit"] = ({"remove": True} if change.get("remove")
                               else {"pixel": point(change["u"], change["v"])})


def _contacts(rows, start, stop, stabilized, times, width, height, camera):
    candidates = detect_bounces(stabilized, times, width, height, camera.corners if camera else None)
    edits = [(i-start, rows[i]["contact_edit"]) for i in range(start, stop) if "contact_edit" in rows[i]]
    # A manual click on an adjacent frame can refer to the same sub-frame bounce.
    candidates = [e for e in candidates if all(abs(e["frame"]-i) > 1 for i, _ in edits)]
    for i, edit in edits:
        if not edit.get("remove"):
            xy = _transform(edit["pixel"], np.linalg.inv(_matrix(rows[start+i])))
            candidates.append(dict(frame=i, time=times[i], x=xy[0], y=xy[1], source="manual", support=1))
    return sorted(candidates, key=lambda e: e["time"])


def _restore_camera(data):
    return Camera(**{k: np.asarray(v) if k in {"K", "R", "translation", "corners"} else v
                     for k, v in data.items()})


def solve(state, title, report=noop):
    path = check_source(state["source"])
    rows, shots = state["frames"], state["shots"]
    width, height = state["width"], state["height"]
    samples, events, segments, warnings = [], [], [], []
    has_people = any(row["people"] for row in rows)
    if has_people:
        from .players import place_players
    for shot_id, shot in enumerate(shots):
        start = shot["start"]
        stop = shots[shot_id+1]["start"] if shot_id+1 < len(shots) else len(rows)
        report(.76 + .21 * start/len(rows), f"正在标定机位与拟合球路（{shot_id+1}/{len(shots)}）")
        if not shot.get("camera"):
            try:
                shot["camera"] = _calibrate_shot(path, rows, start, stop).to_dict()
                shot.pop("error", None)
            except CalibrationError as error:
                shot.update(camera=None, error=str(error))
        camera = _restore_camera(shot["camera"]) if shot["camera"] else None
        if camera is None:
            warnings.append(f"第 {start}–{stop-1} 帧需要手工标定球台。")
        stabilized, obs, times = [], [], []
        for i in range(start, stop):
            row = rows[i]
            warp = _matrix(row)
            ball = row["ball"]
            uv = (ball["x"], ball["y"]) if ball else (None, None)
            confidence = float(ball["confidence"]) if ball else 0.
            ref = _transform(uv, np.linalg.inv(warp)) if ball else (None, None)
            stabilized.append({"x": ref[0], "y": ref[1], "confidence": confidence} if ball else None)
            obs.append(dict(frame=i, t=row["t"], u=ref[0], v=ref[1], confidence=confidence))
            times.append(row["t"])
            table = _transform(camera.corners, warp).round(1).tolist() if camera else None
            persons = place_players(row["people"], camera, warp) if row["people"] else []
            samples.append(dict(frame=i, t=row["t"], pts=row["pts"], shot=shot_id,
                                reference_to_image=row["warp"], u=uv[0], v=uv[1], confidence=confidence,
                                source=ball["source"] if ball else "missing", x=None, y=None, z=None,
                                segment=None, quality="unavailable", players=persons, table_corners=table))
        anchors = []
        for event in _contacts(rows, start, stop, stabilized, times, width, height, camera):
            fid = start + event["frame"]
            ref_uv = [event["x"], event["y"]]
            pixel = _transform(ref_uv, _matrix(rows[fid]))
            xy = camera.intersect(ref_uv, z=.020)[:2] if camera else (np.nan, np.nan)
            # A physical table contact must fall on its surface. Keep image-only candidates reviewable.
            on_table = abs(xy[0]) <= .7825 and abs(xy[1]) <= 1.39
            if on_table:
                anchors.append(dict(frame=fid, t=event["time"], u=ref_uv[0], v=ref_uv[1]))
            events.append(dict(frame=fid, t=event["time"], type="bounce", source=event["source"],
                               shot=shot_id, support=event["support"], u=pixel[0], v=pixel[1],
                               x=xy[0] if on_table else None, y=xy[1] if on_table else None))
        if camera and anchors and not state["timing_fallback"]:
            result = reconstruct(camera, obs, anchors)
            for seg in result["segments"]:
                segments.append(dict(seg, id=f'{shot_id}-{seg["id"]}', shot=shot_id))
            by_frame = {c["frame"]: c for c in result["contacts"] if "fitted_t" in c}
            for event in events:
                if event["shot"] == shot_id and event["frame"] in by_frame:
                    event["fitted_t"] = by_frame[event["frame"]]["fitted_t"]
            for point in result["samples"]:
                sample = samples[point["frame"]]
                sample.update({k: point[k] for k in ("x", "y", "z", "quality", "reprojection_px") if k in point})
                if point.get("segment") is not None:
                    sample["segment"] = f'{shot_id}-{point["segment"]}'
    if state["timing_fallback"]:
        warnings.append("部分帧缺少可靠时间戳，已停用空中球路拟合。")
    if not any(s["z"] is not None for s in samples):
        warnings.append("本段尚无满足拟合条件的空中球路，可在原片逐帧复核球点与台角。")
    duration = rows[-1]["t"] + (float(np.median(np.diff([r["t"] for r in rows]))) if len(rows)>1 else 1/state["fps"])
    replay = dict(schema_version=1, title=title, width=width, height=height, fps=state["fps"],
                  duration=duration, frame_count=len(samples), samples=samples, events=events,
                  segments=segments, calibration=shots[0]["camera"], shots=shots, warnings=warnings,
                  ball_source=state["ball_source"], time_base=state.get("time_base"),
                  video_sha256=state["source"].get("sha256"), coordinates="metres; table centre; X width, Y length, Z up")
    add_presentation(replay, rows)
    replay["watch"] = analyze_watch(replay)
    return replay


def add_presentation(replay, rows):
    """The viewer uses derived positions. Raw observations and XYZ remain exportable."""
    samples, shots = replay["samples"], replay["shots"]
    by_shot = [[] for _ in shots]
    for event in replay["events"]:
        by_shot[event["shot"]].append(event)
    for i, shot in enumerate(shots):
        start = shot["start"]
        end = shots[i+1]["start"] if i+1 < len(shots) else len(samples)
        camera = _restore_camera(shot["camera"]) if shot.get("camera") else None
        if camera and any(s["players"] for s in samples[start:end]):
            from .players import present_players
            present_players(samples[start:end], rows[start:end], camera)
        present_ball(samples[start:end], camera, by_shot[i])
    replay["presentation_version"] = 1


def upgrade_replay(state, replay):
    """Enrich legacy sessions in the read cache only, never overwrite their files."""
    if any(not shot.get("camera") for shot in replay["shots"]):
        try:
            # Older sessions may have cached a calibration failure. Reuse all
            # detector outputs and user corrections, retry just the failed shots.
            check_source(state["source"])
        except (ValueError, OSError):
            pass  # Keep cached evidence available for export without the clip.
        else:
            replay.update(solve(state, replay["title"]))
            return
    add_presentation(replay, state["frames"])
