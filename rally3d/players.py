"""COCO person boxes, visible BlazePose joints and court-relative placement."""

from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from participant.basketball.participant.player_detector import PlayerDetector, weights_path


POSE_MODEL = Path(__file__).parent / "models/pose_estimation_mediapipe_2023mar.onnx"
FLOOR = -.76


def _session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _match_cost(old, new):
    a, b = np.asarray(old), np.asarray(new)
    wh = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = wh[0] * wh[1]
    iou = intersection / max(1, np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - intersection)
    distance = np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2) / max(1, a[3]-a[1], b[3]-b[1])
    return 1 - iou + distance


class PeopleTracker:
    """Run on RGB frames, optionally with annotated player boxes in source pixels."""

    def __init__(self):
        self._pose = _session(POSE_MODEL)
        self._people = None  # Load only when the caller needs image-based person boxes.
        self._previous = {}
        self._next_id = 1
        self._last_frame = -1

    def reset_tracks(self):
        """Drop image-space associations at a camera cut; keep identifiers unique."""
        self._previous.clear()
        self._last_frame = -1

    def _joints(self, rgb, box):
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * 1.22
        if side < 20:
            return None
        corner = (np.asarray([x0+x1, y0+y1]) - side) / 2
        transform = np.array([[256/side, 0, -corner[0]*256/side],
                              [0, 256/side, -corner[1]*256/side]])
        crop = cv2.warpAffine(rgb, transform, (256, 256), borderMode=cv2.BORDER_CONSTANT)
        tensor = crop[None].astype(np.float32) / 255.
        screen, confidence, relative = self._pose.run(
            ["Identity", "Identity_1", "Identity_4"], {"input_1": tensor})
        confidence = float(confidence.item())
        if confidence < .55:
            return None
        screen = screen.reshape(-1, 5)[:33]
        relative = relative.reshape(-1, 3)[:33]
        uv = screen[:, :2] * (side / 256) + corner
        # Presence and visibility are independent logits in the original model.
        score = 1 / (1 + np.exp(-np.clip(screen[:, 3:].min(axis=1), -50, 50)))
        h, w = rgb.shape[:2]
        keep = ((score >= .55) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
                & (uv[:, 1] >= 0) & (uv[:, 1] < h) & np.isfinite(relative).all(axis=1))
        if keep[11:29].sum() < 4:
            return None
        return {
            "joints2d": [p.tolist() if good else None for p, good in zip(uv, keep)],
            "relative3d": [p.tolist() if good else None for p, good in zip(relative, keep)],
            "joint_scores": score.tolist(), "pose_confidence": confidence,
        }

    def observe(self, rgb, frame, boxes=None):
        h, w = rgb.shape[:2]
        if boxes is None:
            if self._people is None:
                session = _session(weights_path())
                self._people = PlayerDetector(lambda inp: session.run(None, {"images": inp})[0],
                                              classes=[0], layout="e2e", top_k=24)
            detections = self._people.detect(rgb)
            boxes = [{"box": d[:4].tolist(), "box_confidence": float(d[4])} for d in detections
                     if d[3]-d[1] > .065*h and d[2]-d[0] > .012*w]
            boxes = sorted(boxes, key=lambda b: b["box"][3]-b["box"][1], reverse=True)[:8]
            source = "person_detector"
        else:
            source = "annotation"
        people = []
        for entry in boxes:
            box = list(map(float, entry["box"]))
            person = {"box": box, "box_source": source, "frame_size": [w, h],
                      "joints2d": [None]*33, "relative3d": [None]*33}
            if "box_confidence" in entry:
                person["box_confidence"] = entry["box_confidence"]
            info = self._joints(rgb, box)
            if info is None:
                # The table often hides the lower half of the far player. A box
                # detector may stop at the tabletop. Give the pose model a
                # second, taller crop; only retain landmarks inside the actual
                # person box in this partial-body recovery path.
                taller = [*box[:3], box[3] + .62*(box[3]-box[1])]
                info = self._joints(rgb, taller)
                if info is not None:
                    for k, uv in enumerate(info["joints2d"]):
                        if uv is not None and not (box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3]):
                            info["joints2d"][k] = info["relative3d"][k] = None
            if info is not None:
                person.update(info)
            people.append(person)
        if frame <= self._last_frame:
            self.reset_tracks()
        self._last_frame = frame
        self._previous = {i: item for i, item in self._previous.items() if frame - item[0] <= 5}
        ids = list(self._previous)
        if people and ids:
            cost = np.array([[_match_cost(self._previous[i][1], p["box"]) for p in people] for i in ids])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1.22:
                    people[c]["id"] = ids[r]
        for p in people:
            if "id" not in p:
                p["id"] = self._next_id
                self._next_id += 1
            self._previous[p["id"]] = frame, p["box"]
        return people


def _reference_uv(uv, inverse):
    hom = inverse @ np.r_[uv, 1.]
    return hom[:2] / hom[2] if abs(hom[2]) > 1e-8 else np.full(2, np.nan)


def _place_one(person, camera, inverse):
    """Attach a visible foot to the floor and check against observed body pixels."""
    box = person["box"]
    uv = np.array([p if p is not None else [np.nan]*2 for p in person["joints2d"]])
    rel = np.array([p if p is not None else [np.nan]*3 for p in person["relative3d"]]) @ camera.R
    ref = np.array([_reference_uv(p, inverse) for p in uv])
    poly = np.asarray(camera.corners, np.float32)
    box_height = box[3]-box[1]
    bottom = _reference_uv([(box[0]+box[2])/2, box[3]], inverse)
    approximate = camera.intersect(bottom, FLOOR)
    hips = [p for p in ref[[23, 24]] if np.isfinite(p).all()]
    if hips:
        approx_hips = camera.intersect(np.mean(hips, axis=0), .1)
        if np.isfinite(approx_hips).all():
            approximate = approx_hips
    far_occlusion = (np.dot(approximate[:2], camera.centre[:2]) < 0
                     and cv2.pointPolygonTest(poly, tuple(bottom), True) >= -max(8., .085*box_height))
    feet = []
    scores = person.get("joint_scores", [0.] * 33)
    for k in (27, 28, 29, 30, 31, 32):
        if not np.isfinite(ref[k]).all():
            continue
        if far_occlusion or cv2.pointPolygonTest(poly, tuple(ref[k]), True) >= 0:
            # The line of sight reaches the opaque table before reaching the floor.
            person["joints2d"][k] = None
            ref[k] = np.nan
        elif k >= 29 and scores[k] >= .7:
            feet.append(k)
    if not feet:
        return approximate
    foot = min(feet, key=lambda k: rel[k, 2])
    floor_hit = camera.intersect(ref[foot], FLOOR)
    # Only ground centers in the playing area can anchor a court skeleton.
    if (not np.isfinite(floor_hit).all() or abs(floor_hit[0]) > 3.4
            or not .95 <= abs(floor_hit[1]) <= 6.5):
        return approximate
    if hips and np.isfinite(approximate).all() and np.linalg.norm(floor_hit[:2]-approximate[:2]) > 1.9:
        return approximate
    delta = rel - rel[foot]
    body_idx = np.array([k for k in (0,11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32)
                         if np.isfinite(ref[k]).all() and np.isfinite(delta[k]).all()])
    if len(body_idx) < 8:
        return approximate
    pixel_scale = max(box[3]-box[1], 30.)

    def xyz(parameters):
        return floor_hit + [parameters[0], parameters[1], 0.] + parameters[2] * delta

    def residual(p):
        reprojection = (camera.project(xyz(p)[body_idx]) - ref[body_idx]) / pixel_scale
        return np.r_[reprojection.ravel(), p[0]*.3, p[1]*.3, (p[2]-1.)*.2]

    fit = least_squares(residual, [0., 0., 1.], bounds=([-.22,-.22,.72], [.22,.22,1.35]),
                        loss="soft_l1", f_scale=.035, max_nfev=24)
    world = xyz(fit.x)
    distances = np.linalg.norm(camera.project(world[body_idx]) - ref[body_idx], axis=1)
    if (not fit.success or np.median(distances) > .10*pixel_scale
            or np.nanmin(world[:, 2]) < FLOOR-.14):
        return approximate
    person["joints3d"] = [p.tolist() if np.isfinite(ref[k]).all() else None for k, p in enumerate(world)]
    credible_feet = [world[k] for k in feet if abs(world[k, 2]-FLOOR) < .13]
    centre = np.mean(credible_feet, axis=0)
    person["position"] = [float(centre[0]), float(centre[1]), FLOOR]
    person["placement"] = "visible_foot_floor_prior"
    person["pose_reprojection_median_px"] = float(np.median(distances))
    return centre


def place_players(people, camera, warp=None):
    """Filter officials/spectators by court location. No foot evidence means 2D only."""
    inverse = np.eye(3) if warp is None else np.linalg.inv(warp)
    selected = []
    for raw in people:
        person = {**raw, "joints2d": list(raw["joints2d"]), "position": None,
                  "joints3d": [None]*33, "placement": "image_only"}
        annotated = person["box_source"] == "annotation"
        box = person["box"]
        w, h = person["frame_size"]
        if box[3] > .985*h:
            # With a clipped box the model may fold unseen legs into the crop.
            person["joints2d"][27:33] = [None]*6
        if camera is not None:
            ground = _place_one(person, camera, inverse)
            if not annotated and (not np.isfinite(ground).all() or abs(ground[0]) > 2.7
                                  or not .8 < abs(ground[1]) < 5.6):
                continue
        elif not annotated and (box[3]-box[1] < .27*h or not
                                .12*w < (box[0]+box[2])/2 < .88*w):
            continue
        # Keep source labels even when the pose estimator abstains.
        if not annotated and not any(person["joints2d"]):
            continue
        for key in ("relative3d", "frame_size", "joint_scores"):
            person.pop(key, None)
        selected.append(person)
    # An occluding table may produce both torso-only and full-person detections.
    # Suppress nested boxes only if the estimated head and shoulders coincide.
    unique = []
    for p in sorted(selected, key=lambda p: -(p["box"][3]-p["box"][1])):
        duplicate = False
        if p["box_source"] == "person_detector":
            a = np.asarray(p["box"])
            for other in unique:
                b = np.asarray(other["box"])
                overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
                if np.prod(overlap) < .75*np.prod(a[2:]-a[:2]):
                    continue
                dist = [np.linalg.norm(np.subtract(p["joints2d"][k], other["joints2d"][k]))
                        for k in (0,11,12) if p["joints2d"][k] and other["joints2d"][k]]
                if len(dist) >= 3 and np.median(dist) < .085*(a[3]-a[1]):
                    duplicate = True
                    break
        if not duplicate:
            unique.append(p)
    return sorted(unique, key=lambda p: p["id"])


def _view_pose(person, raw, camera, inverse):
    """Place visible landmarks when feet are cropped or hidden by the table."""
    uv = np.asarray([p if p else [np.nan]*2 for p in person["joints2d"]])
    rel = np.asarray([p if p else [np.nan]*3 for p in raw["relative3d"]]) @ camera.R
    valid = np.isfinite(uv[:, 0]) & np.isfinite(rel).all(axis=1)
    if not (valid[11] and valid[12]):
        return None
    grounded = person["position"] is not None
    if grounded:
        position = np.asarray(person["position"])
        world = np.array([p if p else [np.nan]*3 for p in person["joints3d"]])
    else:
        # The pose network predicts metric offsets relative to the hips.
        # Back-project the torso, then use each visible joint's observed ray
        # and predicted relative camera depth. Do not invent hidden feet.
        ref = uv @ inverse[:2, :2].T + inverse[:2, 2]
        root = [23, 24] if valid[23:25].all() else [11, 12]
        centre = camera.intersect(ref[root].mean(axis=0), .085 if root[0] == 23 else .51)
        if not np.isfinite(centre).all():
            return None
        centre -= rel[root].mean(axis=0)
        # With a low camera, a tiny error in hip height can move the feet
        # several metres along the ray. Regularise only this uncertain depth.
        ray = centre - camera.centre
        ray /= max(np.linalg.norm(ray), 1e-6)
        expected = np.array([0., np.copysign(2.15, centre[1]), .085])
        weighted = ray / np.square([1., .72, .14])
        centre += ray * np.clip(weighted @ (expected-centre) / (weighted @ ray), -1.6, 1.6)
        position = np.r_[centre[:2], FLOOR]
        if abs(position[1]) < .9 or abs(position[1]) > 4.7 or abs(position[0]) > 2.4:
            return None
        rays = np.column_stack((ref, np.ones(len(ref)))) @ np.linalg.inv(camera.K).T @ camera.R
        depth = (rel + centre - camera.centre) @ camera.R[2]
        world = camera.centre + rays * depth[:, None]
        world[~valid] = np.nan
        # Tiny seated spectators at the image margin can be reported as a
        # partial pose. Check scale in court metres, independently of zoom.
        breadth = np.linalg.norm(world[11] - world[12])
        if not .17 < breadth < .68:
            return None
    if not np.isfinite(world[11:13]).all():
        return None
    body = world - position
    body[(body[:, 2] < -.13) | (body[:, 2] > 2.22) |
         (np.linalg.norm(body[:, :2], axis=1) > 1.45)] = np.nan
    body[:, 2] = np.maximum(body[:, 2], 0)
    return dict(position=position, body=body, grounded=grounded, box=person["box"], id=person["id"],
                shoulders=uv[11:13].mean(axis=0))


def _smooth_pose(track, samples, times, track_id):
    """Filter translation separately from limb motion. Only bridge short gaps."""
    frames = np.asarray([i for i, _ in track])
    stamp = times[frames]
    poses = [p for _, p in track]
    roots = np.array([p["position"] for p in poses])
    body = np.array([p["body"] for p in poses])
    visible = np.isfinite(body).all(axis=-1)
    body[~visible] = 0.
    for i in range(frames[0], frames[-1]+1):
        a, b = np.searchsorted(stamp, [times[i]-.14, times[i]+.14])
        near = np.arange(a, b)
        if not len(near):
            continue
        dt = stamp[near] - times[i]
        closest = near[np.argmin(abs(dt))]
        # Median rejection suppresses pose scale flips. Preserve quick wrist
        # movements with a shorter filter than the one used for the feet.
        distance = np.linalg.norm(roots[near] - np.median(roots[near], axis=0), axis=1)
        weights = np.exp(-.5*(dt/.074)**2) / (1 + (distance/.37)**2)
        root = np.average(roots[near], weights=weights, axis=0)
        joint_weights = np.exp(-.5*(dt/.037)**2)[:, None] * visible[near]
        joint_sum = joint_weights.sum(axis=0)
        offset = (body[near]*joint_weights[..., None]).sum(axis=0) / np.maximum(joint_sum[:, None], 1e-8)
        before = (visible[near] & (dt[:, None] <= 0)).any(axis=0)
        after = (visible[near] & (dt[:, None] >= 0)).any(axis=0)
        keep = before & after & (joint_sum > .015)
        joints = [p.round(4).tolist() if ok else None for p, ok in zip(root+offset, keep)]
        source = "interpolated" if frames[closest] != i else (
            "foot" if poses[closest]["grounded"] else "torso")
        samples[i]["display_players"].append(dict(
            id=track_id, source=source, position=root.round(4).tolist(), joints3d=joints))


def _shoulder_distance(a, b):
    height = max(p["box"][3]-p["box"][1] for p in (a, b))
    return np.linalg.norm(a["shoulders"]-b["shoulders"]) / max(1., height)


def _same_pose(a, b):
    if a["position"][1] * b["position"][1] <= 0:
        return False
    if _shoulder_distance(a, b) < .09:
        return True
    if a["grounded"] == b["grounded"]:
        return False
    full, partial = (a, b) if a["grounded"] else (b, a)
    box, torso = np.asarray(full["box"]), np.asarray(partial["box"])
    overlap = np.maximum(0., np.minimum(box[2:], torso[2:]) - np.maximum(box[:2], torso[:2]))
    return (torso[3] - torso[1] < .6*(box[3]-box[1])
            and np.prod(overlap) > .90*np.prod(torso[2:]-torso[:2]))


def present_players(samples, rows, camera):
    """Associate brief detector ID changes within a shot, leaving raw IDs intact."""
    tracks = []
    active = []
    court_ids = {p["id"] for s in samples for p in s["players"]}
    for i, (s, row) in enumerate(zip(samples, rows)):
        s["display_players"] = []
        active = [track for track in active if s["t"] - samples[track[-1][0]]["t"] <= .20]
        raw = {p["id"]: p for p in row["people"]}
        inverse = np.linalg.inv(np.vstack((row["warp"], [0., 0., 1.])))
        poses = []
        accepted = {p["id"]: p for p in s["players"]}
        # Favour the full body over a nested torso detection at the same
        # shoulder location. Both can have stable IDs on either side of a gap.
        for key in sorted(raw, key=lambda k: k not in accepted):
            detection = raw[key]
            if key not in court_ids:
                continue
            person = accepted.get(key)
            if person is None:
                # A crouch can invalidate a single-frame ground intersection
                # even for a known player. Keep only the measured upper body.
                person = dict(detection, position=None, joints2d=detection["joints2d"][:25]+[None]*8)
            box = person["box"]
            if (person["position"] is None and detection.get("box_source") == "person_detector"
                    and box[3]-box[1] < .10*camera.height):
                continue
            pose = _view_pose(person, detection, camera, inverse)
            if pose is None:
                continue
            same = next((j for j, p in enumerate(poses) if _same_pose(p, pose)), None)
            if same is None:
                poses.append(pose)
            elif pose["grounded"] and not poses[same]["grounded"]:
                poses[same] = pose
        matched = set()
        if active and poses:
            cost = np.full((len(active), len(poses)), 10.)
            for a, track in enumerate(active):
                prev = track[-1][1]
                for b, p in enumerate(poses):
                    if p["position"][1]*prev["position"][1] <= 0:
                        continue
                    distance = np.linalg.norm(p["position"]-prev["position"])
                    image_cost = min(_match_cost(p["box"], prev["box"]), 4*_shoulder_distance(p, prev))
                    cost[a, b] = (image_cost + .25*distance
                                  - (.6 if p["id"] == prev["id"] else 0.))
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] < 1.45:
                    active[a].append((i, poses[b]))
                    matched.add(b)
        for j, pose in enumerate(poses):
            if j not in matched:
                track = [(i, pose)]
                tracks.append(track)
                active.append(track)
    times = np.asarray([s["t"] for s in samples])
    for track_id, track in enumerate(tracks, 1):
        if len(track) >= 3 or any(p["grounded"] for _, p in track):
            _smooth_pose(track, samples, times, track_id)
