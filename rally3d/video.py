"""Presentation-order decoding, frame-accurate evidence and the local clip catalog."""
from hashlib import sha256
from functools import lru_cache
from pathlib import Path
import json

import av
import cv2
import numpy as np

from .runtime import ROOT

VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".ts"}


def catalog():
    public = ROOT / "participant/pingpang/public_data"
    result = {}
    if (public / "manifest.json").is_file():
        for row in json.loads((public / "manifest.json").read_text("utf-8"))["videos"]:
            path = public / row["path"]
            if path.is_file():
                result[row["video_id"]] = (path, f'{row["video_id"]} · {row["angle"]} · {path.stem.split("[")[-1].split("]")[0]}')
    train = ROOT / "pp_train_data/rallies_videos"
    for path in sorted(train.glob("*/*.mp4")):
        name = f"{path.parent.name}/{path.stem}"
        result[f"train-{name.replace('/', '-')}"] = (path, "训练回合 " + name)
    return result


def input_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in VIDEO_TYPES:
        raise ValueError("请选择存在的本地视频文件（MP4、MOV、MKV、AVI、WebM 或 TS）。")
    return path


def source_record(path):
    stat = path.stat()
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    digest = sha256()
    with path.open("rb") as source:
        block = source.read(1024 * 1024)
        while block:
            digest.update(block)
            block = source.read(1024 * 1024)
    return {"path": name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest.hexdigest()}


def check_source(record):
    path = input_path(ROOT / record["path"])
    stat = path.stat()
    if stat.st_size != record["size"]:
        raise ValueError("原视频大小已改变，请重新解析。")
    if stat.st_mtime_ns != record["mtime_ns"] and _content_hash(path, stat.st_mtime_ns) != record.get("sha256"):
        raise ValueError("原视频已更换或修改，请重新解析，以保证帧号对应。")
    return path


@lru_cache(maxsize=8)
def _content_hash(path, mtime):
    return source_record(path)["sha256"]


def frame_rgb(path, target_pts, index):
    """Seek to an earlier keyframe then match the original presentation timestamp."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if target_pts is not None:
            try:
                container.seek(target_pts, stream=stream, backward=True)
                for picture in container.decode(stream):
                    if picture.pts == target_pts:
                        return picture.to_ndarray(format="rgb24")
                    if picture.pts is not None and picture.pts > target_pts:
                        break
            except (av.FFmpegError, ValueError, OverflowError):
                pass
    with av.open(str(path)) as container:
        for n, picture in enumerate(container.decode(video=0)):
            if n == index:
                return picture.to_ndarray(format="rgb24")
    raise ValueError("无法读取该原始帧。")


class ShotRegistration:
    """Register each frame directly to the shot anchor, avoiding cumulative drift."""
    def __init__(self):
        self.reference = None
        self.features = None

    def update(self, rgb):
        height, width = rgb.shape[:2]
        factor = min(1., 640 / width)
        gray = cv2.cvtColor(cv2.resize(rgb, None, fx=factor, fy=factor), cv2.COLOR_RGB2GRAY)
        if self.reference is not None and self.features is not None and len(self.features) >= 16:
            current, valid, _ = cv2.calcOpticalFlowPyrLK(self.reference, gray, self.features, None)
            back, back_valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.reference, current, None)
            src = self.features.reshape(-1, 2)
            dst = current.reshape(-1, 2)
            good = valid.ravel().astype(bool) & back_valid.ravel().astype(bool)
            good &= np.linalg.norm(back.reshape(-1, 2) - src, axis=1) < 1.0
            if good.sum() >= 14:
                a, inliers = cv2.estimateAffinePartial2D(src[good], dst[good], ransacReprojThreshold=1.6)
                if a is not None and inliers is not None:
                    keep = inliers.ravel().astype(bool)
                    spread = np.ptp(src[good][keep], axis=0) if keep.any() else (0., 0.)
                    scale = np.linalg.norm(a[0, :2])
                    if (keep.sum() >= max(14, .27 * len(src)) and
                            spread[0] > .32 * gray.shape[1] and spread[1] > .17 * gray.shape[0] and
                            .86 < scale < 1.16 and abs(a[0, 1]) < .10 and
                            np.linalg.norm(a[:, 2]) < .14 * gray.shape[1]):
                        a[:, 2] /= factor
                        return False, np.vstack([a, [0., 0., 1.]])
        # Avoid station logos and scoreboards as the sole camera reference.
        mask = np.zeros_like(gray)
        h, w = gray.shape
        mask[int(.09*h):int(.89*h), int(.06*w):int(.94*w)] = 255
        self.features = cv2.goodFeaturesToTrack(gray, 240, .012, 6, mask=mask)
        self.reference = gray
        return True, np.eye(3)
