"""Render project rally v000038, frames 50–82, as an annotated quarter-speed MP4."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flight_fit import CLIP, CORNERS, CORNER_PIXELS, OUT, PUBLIC, ROOT

sys.path.insert(0, str(ROOT / "out/pydeps"))
import av


FIRST, LAST = 50, 82
# Manual surface edges on frame 60 and on the nearby 70/76-frame reference.
CALIBRATIONS = {60: [[407,630],[1024,675],[1296,454],[822,428]], 77: CORNER_PIXELS}
WIDTH, HEIGHT = 1280, 720
WHITE, INK, MUTED = "#ecf3f5", "#132a34", "#a8c0c6"
YELLOW, TEAL, RED = "#ffcf58", "#5bd6bf", "#ff9986"
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
FONTS = {size: ImageFont.truetype(str(FONT_DIR / "msyh.ttc"), size) for size in (17, 19, 22, 29)}


def records(path):
    return [row for row in map(json.loads, path.read_text().splitlines())
            if row["video_id"] == CLIP and FIRST <= row["frame_id"] <= LAST]


def main():
    manifest = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    clip = next(v for v in manifest["videos"] if v["video_id"] == CLIP)
    assert clip["fps"] == 25
    tracks = json.loads((ROOT/"dev_pingpang/iteration2/vote_tracks.json").read_text())[CLIP]
    points = {p["frame_id"]: p for p in tracks}
    predicted = records(ROOT/"out/pingpang_v2/predictions.jsonl")
    valid = [e for e in records(PUBLIC/"gt_public.jsonl") if e["valid"]]
    # Greedy matching is unambiguous for these three separated event windows.
    unused = list(valid)
    for event in predicted:
        match = next((e for e in unused if abs(e["frame_id"]-event["frame_id"]) <= 1
                      and np.hypot(e["x"]-event["x"],e["y"]-event["y"]) <= 50),None)
        event["matched"] = match is not None
        if match is not None:
            unused.remove(match)
        if event["frame_id"] in CALIBRATIONS:
            pixels = np.array(CALIBRATIONS[event["frame_id"]], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(pixels, CORNERS[:, :2].astype(np.float32).copy())
            xy = cv2.perspectiveTransform(np.array([[[event["x"],event["y"]]]],dtype=np.float32),transform)
            event["table_xy"] = xy[0,0]
    cap = cv2.VideoCapture(str(PUBLIC / clip["path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES,FIRST)
    output = OUT/"project_replay.mp4"
    with av.open(str(output), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.options = {"crf":"21","preset":"fast"}
        for frame_id in range(FIRST, LAST+1):
            ok, raw = cap.read()
            if not ok:
                raise OSError(f"Cannot decode source frame {frame_id}")
            canvas = Image.new("RGB",(WIDTH,HEIGHT),INK)
            source = cv2.resize(raw,(912,513),interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(cv2.cvtColor(source,cv2.COLOR_BGR2RGB)), (22,91))
            draw = ImageDraw.Draw(canvas)
            def label(xy, value, size=19, color=WHITE):
                draw.text(xy,value,font=FONTS[size],fill=color)
            def on_image(pt):
                return (22+pt["x"]*.475,91+pt["y"]*.475)
            def dot(xy, radius, color, solid=False):
                x,y=xy
                draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2,
                             fill=color if solid else None)
            label((22,14),"比赛原片与落点回放",29)
            label((24,54),"原片上的球心观测  /  球台平面上的触台候选",17,MUTED)
            label((973,26),f"原帧 {frame_id:03d}   ·   0.25× 慢放",22)
            # Retain consecutive observed points only. Missing frames break the tail.
            for i in range(max(FIRST+1, frame_id-7), frame_id+1):
                if i in points and i-1 in points:
                    draw.line([on_image(points[i-1]),on_image(points[i])],fill=YELLOW,width=3)
            if frame_id in points:
                dot(on_image(points[frame_id]),8,YELLOW)
            active = [e for e in predicted if 0 <= frame_id-e["frame_id"] <= 3]
            for e in active:
                color = TEAL if e["matched"] else RED
                dot(on_image(e),10,color)
            label((962,89),"触台位置",22)
            label((962,126),"远端",17,MUTED)
            # Table scale is the same in both axes.
            cx,cy,scale=1110,302,104
            bounds=(cx-.7625*scale,cy-1.37*scale,cx+.7625*scale,cy+1.37*scale)
            draw.rectangle(bounds,fill="#315952",outline="#b5dad3",width=2)
            draw.line([(cx,bounds[1]),(cx,bounds[3])],fill="#71968e")
            draw.line([(bounds[0]-7,cy),(bounds[2]+7,cy)],fill=WHITE,width=2)
            for e in predicted:
                if e["frame_id"] <= frame_id and "table_xy" in e:
                    x,y = e["table_xy"]
                    xy=(cx+x*scale,cy-y*scale)
                    dot(xy,6,TEAL,True)
                    label((xy[0]+9,xy[1]-14),str(e["frame_id"]),17)
            label((962,437),"近端",17,MUTED)
            label((962,481),"事件复核",22)
            for j,e in enumerate(predicted):
                occurred=e["frame_id"] <= frame_id
                desc="与标注匹配" if e["matched"] else "无匹配标注"
                status=desc if occurred else "尚未到达"
                color=(TEAL if e["matched"] else RED) if occurred else MUTED
                label((963,521+j*28),f"第 {e['frame_id']} 帧  ·  {status}",17,color)
            status="有二维检测" if frame_id in points else "本帧缺少二维检测"
            label((22,617),f"黄色轨迹：{status}     绿色：匹配的触台候选     珊瑚色：未匹配候选",19)
            label((22,661),"项目公开片段 v000038    /    球台由人工四角映射    /    公开标注仅用于事后匹配",17,MUTED)
            rgb = np.asarray(canvas)
            for _ in range(4):
                video = av.VideoFrame.from_ndarray(rgb,format="rgb24")
                for packet in stream.encode(video):
                    container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    cap.release()
    print(output, f"{(LAST-FIRST+1)*4} frames at 25 fps")
    for e in predicted:
        print(e["frame_id"],e["matched"],e.get("table_xy"))


if __name__ == "__main__":
    main()
