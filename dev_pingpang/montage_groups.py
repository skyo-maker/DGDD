"""Make a compact scene inventory from the first frame of each source group."""

from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
images = []
for group in sorted((ROOT / "pp_train_data" / "rallies_videos").iterdir()):
    if not group.is_dir():
        continue
    video = next(group.glob("*.mp4"))
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(video)
    frame = cv2.resize(frame, (320, 180))
    cv2.putText(frame, group.name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    images.append(frame)
canvas = np.vstack([np.hstack(images[i:i+5]) for i in range(0, len(images), 5)])
cv2.imwrite(str(ROOT / "dev_pingpang" / "train_groups.jpg"), canvas)
