"""Reproduce the monocular sensitivity experiment on public clip v000038."""

import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PUBLIC = ROOT / "participant/pingpang/public_data"
CLIP = "v000038"
FPS = 25.0
FRAMES = np.arange(70, 77)
TRAIN = FRAMES % 2 == 0
CONTACT_HEIGHT = 0.020  # centre of a 40 mm ball
HALF_WIDTH, HALF_LENGTH = 0.7625, 1.37
GRAVITY = np.array([0., 0., -9.81])
# x points across the table to screen-right, y away from the near end, z up.
CORNERS = np.array([[-HALF_WIDTH, -HALF_LENGTH, 0], [HALF_WIDTH, -HALF_LENGTH, 0],
                    [HALF_WIDTH, HALF_LENGTH, 0], [-HALF_WIDTH, HALF_LENGTH, 0]])
# Manual outside edge intersections from frames 70/76, using the visible frame
# for each occluded point. Approximate outer top edges of the net posts are
# withheld from calibration; their visible silhouettes span several pixels.
CORNER_PIXELS = np.array([[411.,628.], [1024.,674.], [1293.,454.], [822.,428.]])
POSTS = np.array([[-HALF_WIDTH-.1525,0,.1525], [HALF_WIDTH+.1525,0,.1525]])
POST_PIXELS = np.array([[594.,456.], [1234.,495.]])


def intrinsics(focal):
    return np.array([[focal, 0, 960.], [0, focal, 540.], [0, 0, 1.]])


def calibrate():
    # Zero distortion, centred principal point and square pixels are assumptions.
    ok, rot, trans = cv2.solvePnP(CORNERS, CORNER_PIXELS, intrinsics(2200.), None)
    if not ok:
        raise RuntimeError("No initial camera solution")
    def residual(params):
        pred, _ = cv2.projectPoints(CORNERS, params[:3], params[3:6],
                                    intrinsics(np.exp(params[6])), None)
        return (pred.reshape(-1, 2) - CORNER_PIXELS).ravel()
    fit = least_squares(residual, [*rot.ravel(), *trans.ravel(), np.log(2200.)])
    matrix = intrinsics(np.exp(fit.x[6]))
    rotation = cv2.Rodrigues(fit.x[:3])[0]
    translation = fit.x[3:6]
    def project(world):
        camera = np.asarray(world) @ rotation.T + translation
        return (camera @ matrix.T)[:, :2] / camera[:, 2:3]
    return matrix, rotation, translation, project


def flight(observed, project, anchor):
    # State is given at the annotated bounce frame (77), or its variant.
    origin_frame = 77 if anchor is None else anchor
    def world(position_velocity, frames):
        if anchor is None:
            origin, velocity = position_velocity[:3], position_velocity[3:]
        else:
            origin = np.r_[position_velocity[:2], CONTACT_HEIGHT]
            velocity = position_velocity[2:]
        time = ((np.asarray(frames)-origin_frame)/FPS)[:, None]
        return origin + time*velocity + .5*time**2*GRAVITY
    initial = [0.,-1.,0.02,0.,-5.,-4.] if anchor is None else [0.,-1.,0.,-5.,-4.]
    fitted = least_squares(lambda p: (project(world(p, FRAMES[TRAIN]))-observed[TRAIN]).ravel(),
                           initial, max_nfev=2000)
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return lambda frames: world(fitted.x, frames)


def flight_from_event(observed, project, matrix, rotation, camera_origin, event):
    # Interpret the event pixel as a point on the surface. It is deliberately
    # not a detector observation of the airborne ball centre at an integer time.
    ray = rotation.T @ np.linalg.solve(matrix, [event["x"],event["y"],1.])
    surface = camera_origin - ray * camera_origin[2] / ray[2]
    origin = np.r_[surface[:2], CONTACT_HEIGHT]
    def world(params, frames):
        time = ((np.asarray(frames)-params[3])/FPS)[:,None]
        return origin + time * params[:3] + .5 * time**2 * GRAVITY
    frame = event["frame_id"]
    fit = least_squares(lambda p:(project(world(p, FRAMES[TRAIN]))-observed[TRAIN]).ravel(),
                        [0.,-5.,-4.,frame], bounds=([-np.inf]*3+[frame-1.], [np.inf]*3+[frame+1.]))
    if not fit.success:
        raise RuntimeError(fit.message)
    return lambda frames:world(fit.x, frames), float(fit.x[3]), surface


def main():
    matrix, rotation, translation, project = calibrate()
    camera_origin = -rotation.T @ translation
    if camera_origin[2] <= 0:
        raise RuntimeError("Invalid camera pose")
    manifest = json.loads((PUBLIC/"manifest.json").read_text(encoding="utf-8"))
    clip = next(v for v in manifest["videos"] if v["video_id"] == CLIP)
    assert clip["fps"] == FPS
    events = [json.loads(s) for s in (PUBLIC/"gt_public.jsonl").read_text().splitlines()]
    event = next(e for e in events if e["video_id"]==CLIP and e["frame_id"]==77 and e["valid"])
    auto_events = [json.loads(s) for s in (ROOT/"out/pingpang_v2/predictions.jsonl").read_text().splitlines()]
    auto_event = next(e for e in auto_events if e["video_id"]==CLIP and 76<=e["frame_id"]<=78)
    input_file = ROOT / "dev_pingpang/iteration2/vote_tracks.json"
    tracks = {p["frame_id"]: p for p in json.loads(input_file.read_text())[CLIP]}
    observed = np.array([[tracks[i]["x"],tracks[i]["y"]] for i in FRAMES])
    stats = {"clip":CLIP, "frames":FRAMES.tolist(), "fit_frames":FRAMES[TRAIN].tolist(),
             "withheld_frames":FRAMES[~TRAIN].tolist(), "focal_px":float(matrix[0,0]),
             "corner_errors_px":np.linalg.norm(project(CORNERS)-CORNER_PIXELS,axis=1).tolist(),
             "withheld_post_errors_px":np.linalg.norm(project(POSTS)-POST_PIXELS,axis=1).tolist(),
             "origin_camera_world_m":camera_origin.tolist(), "variants":{}}
    cap = cv2.VideoCapture(str(PUBLIC / clip["path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 76)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise OSError("Cannot read clip")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.2,4.8), gridspec_kw={"width_ratios":[1.45,1]})
    left, right = axes
    left.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    left.scatter(*CORNER_PIXELS.T, marker="+", color="white", s=70, label="标定用台角")
    left.scatter(*POST_PIXELS.T, facecolors="none", edgecolors="#29e6cc", s=100, label="留出检查的网柱")
    left.scatter(*observed.T, facecolors="none", edgecolors="#ffc844", s=45, label="七帧二维球心")
    left.set(xlim=(330,1360), ylim=(725,220), title="比赛第 76 帧及几何参照")
    left.set_xlabel("画面横坐标（px）")
    left.set_ylabel("画面纵坐标（px）")
    left.legend(loc="upper right", fontsize=8, framealpha=.9)
    right.axhline(0, color="#232c30", lw=1, label="台面")
    trajectories = []
    for name, anchor, color in [("free", None,"#666666"), ("bounce_76",76,"#448abc"),
                                ("bounce_77",77,"#007c65"), ("bounce_78",78,"#d07415"),
                                ("event_xy_time",auto_event["frame_id"],"#a92e69")]:
        if name == "event_xy_time":
            evaluate, anchor, surface = flight_from_event(observed, project, matrix, rotation,
                                                          camera_origin, auto_event)
            stats["automatic_contact"] = {"fitted_frame":anchor,"event_input":auto_event,
                                          "surface_xy_m":surface[:2].tolist()}
            label = "V2 落点 + 亚帧时刻"
        else:
            evaluate = flight(observed, project, anchor)
            label = "无触台约束" if anchor is None else f"假定第 {anchor} 帧触台"
        xyz = evaluate(FRAMES)
        if np.min((xyz @ rotation.T + translation)[:,2]) <= 0:
            raise RuntimeError("Flight behind camera")
        image_error = np.linalg.norm(project(xyz)-observed, axis=1)
        xy_contact = evaluate([anchor if anchor is not None else 77])[0,:2]
        contact_on_surface = np.r_[xy_contact, 0.]
        contact_err = np.linalg.norm(project([contact_on_surface])[0]-[event["x"],event["y"]])
        stats["variants"][name] = {"fit_rmse_px":float(np.sqrt(np.mean(image_error[TRAIN]**2))),
                                   "withheld_rmse_px":float(np.sqrt(np.mean(image_error[~TRAIN]**2))),
                                   "at_frame_70_m":xyz[0].tolist(),"at_frame_76_m":xyz[-1].tolist(),
                                   "contact_inside_table":None if anchor is None else bool(
                                       abs(xy_contact[0])<=HALF_WIDTH and abs(xy_contact[1])<=HALF_LENGTH),
                                   "anchor_or_frame77_xy_m":xy_contact.tolist(),
                                   "surface_pixel_distance_to_event":float(contact_err)}
        if anchor is None:
            stats["variants"][name]["height_at_frame_77_m"] = float(evaluate([77])[0,2])
        fine = np.linspace(70,76,60)
        right.plot(fine, evaluate(fine)[:,2], label=label,
                   color=color, linewidth=2)
        for frame, point, err in zip(FRAMES, xyz, image_error):
            trajectories.append([name, int(frame), int(frame % 2 == 0), *point.tolist(), float(err)])
    right.set(xlabel="原始帧号",ylabel="球心高出台面（m）",
              title="不同触台约束下的推算高度")
    right.grid(True,alpha=.2)
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/"flight_sensitivity.png", dpi=155)
    plt.close(fig)
    with (OUT/"flight_samples.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["model","frame","used_in_fit","x_m","y_m","z_m","image_residual_px"])
        writer.writerows(trajectories)
    (OUT/"measurements.json").write_text(json.dumps(stats, indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
