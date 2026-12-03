"""Keyboard review of loose training event candidates and uncovered frames.

Usage: python review_tool.py 24_001 --reviewer alice --pass-id 1
Keys: A/D previous/next frame, W/S previous/next candidate, Space play/pause,
1 contact, 2 racket, 3 other, 4 uncertain, O toggle occlusion, E toggle table
edge, M mark an event at the current frame outside the proposal queue, Q quit.
Click the ball to correct event location before pressing a label key. Labels are
appended to review_labels.jsonl; the original proposal queue stays immutable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
WINDOW = "Pingpong event review"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--reviewer", required=True)
    ap.add_argument("--pass-id", default="1")
    args = ap.parse_args()
    group, clip = args.video_id.split("_")
    doc = json.loads((ROOT/"pp_train_data"/"annotations"/group/
                      f"{clip}.json").read_text(encoding="utf-8"))
    queue = [json.loads(line) for line in (ROOT/"dev_pingpang"/"review_queue.jsonl")
             .read_text(encoding="utf-8").splitlines()
             if json.loads(line)["video_id"] == args.video_id]
    cap = cv2.VideoCapture(str(ROOT/"pp_train_data"/doc["video_path"]))
    frames=[]
    while True:
        ok,im=cap.read()
        if not ok: break
        frames.append(im)
    cap.release()
    assert len(frames)==doc["num_frames"]
    annotation={f["frame_id"]:f for f in doc["frames"]}
    scale=min(1.0,1280/doc["frame_width"])
    state={"idx":0,"frame":queue[0]["frame_id"] if queue else 0,
           "playing":False,"x":None,"y":None,"occluded":False,"table_edge":False}
    output=ROOT/"dev_pingpang"/"review_labels.jsonl"
    existing=set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            if row.get("video_id")==args.video_id and row.get("reviewer")==args.reviewer and row.get("pass_id")==args.pass_id:
                existing.add(row.get("candidate_id"))
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            state["x"]=x/scale
            state["y"]=y/scale
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW,click)
    def show():
        fid=state["frame"]
        image=frames[fid].copy()
        for a in annotation[fid]["annotations"]:
            if a["label"]=="ball":
                for b in a["bbox_xyxy"]:
                    cx=int((b[0]+b[2])/2);cy=int((b[1]+b[3])/2)
                    cv2.circle(image,(cx,cy),10,(0,255,255),2)
            if a["label"]=="table":
                for b in a["bbox_xyxy"]:
                    cv2.rectangle(image,(int(b[0]),int(b[1])),
                                  (int(b[2]),int(b[3])),(255,0,255),2)
        if state["x"] is not None:
            cv2.drawMarker(image,(int(state["x"]),int(state["y"])),
                           (0,0,255),cv2.MARKER_CROSS,30,2)
        q=queue[state["idx"]] if queue else {"candidate_id":"none","frame_id":0}
        info=(f'{args.video_id} frame {fid}/{len(frames)-1}  '
              f'candidate {state["idx"]+1}/{len(queue)} {q["candidate_id"]} '
              f'@{q["frame_id"]} {q.get("source","")} '
              f'{"DONE" if q["candidate_id"] in existing else ""}')
        cv2.rectangle(image,(0,0),(min(image.shape[1],len(info)*12),75),(0,0,0),-1)
        cv2.putText(image,info,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        cv2.putText(image,'A/D frame  W/S candidate  1/2/3/4 label  M missed  Q quit',
                    (10,58),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        if scale<1:
            image=cv2.resize(image,(int(image.shape[1]*scale),
                                    int(image.shape[0]*scale)))
        cv2.imshow(WINDOW,image)
    def nearest_ball(fid):
        boxes=[b for a in annotation[fid]["annotations"] if a["label"]=="ball"
               for b in a["bbox_xyxy"]]
        if len(boxes)==1:
            b=boxes[0];return (b[0]+b[2])/2,(b[1]+b[3])/2
        return None,None
    def save(label,manual=False):
        q=queue[state["idx"]] if queue and not manual else None
        fid=state["frame"]
        x,y=(state["x"],state["y"]) if state["x"] is not None else nearest_ball(fid)
        row={"video_id":args.video_id,"candidate_id":q["candidate_id"] if q else None,
             "source":q["source"] if q else "manual_full_video",
             "frame_id":fid,"x":x,"y":y,"label":label,
             "determinable":label!="uncertain","occluded":state["occluded"],
             "table_edge":state["table_edge"],"reviewer":args.reviewer,
             "pass_id":args.pass_id}
        with output.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        if q: existing.add(q["candidate_id"])
        print(row)
        if not manual and state["idx"]+1<len(queue):
            state["idx"]+=1
            state["frame"]=queue[state["idx"]]["frame_id"]
            state["x"]=state["y"]=None
    while True:
        show()
        key=cv2.waitKey(40 if state["playing"] else 0)&0xff
        if key in (ord('q'),27):break
        if key==ord(' '):state["playing"]=not state["playing"]
        if state["playing"] and key==255:
            state["frame"]=min(len(frames)-1,state["frame"]+1)
        if key==ord('a'):state["frame"]=max(0,state["frame"]-1)
        if key==ord('d'):state["frame"]=min(len(frames)-1,state["frame"]+1)
        if key==ord('w') and queue:
            state["idx"]=max(0,state["idx"]-1)
            state["frame"]=queue[state["idx"]]["frame_id"]
        if key==ord('s') and queue:
            state["idx"]=min(len(queue)-1,state["idx"]+1)
            state["frame"]=queue[state["idx"]]["frame_id"]
        if key==ord('o'):state["occluded"]=not state["occluded"]
        if key==ord('e'):state["table_edge"]=not state["table_edge"]
        if key in (ord('1'),ord('2'),ord('3'),ord('4')):
            save({ord('1'):"contact",ord('2'):"racket",ord('3'):"other",
                  ord('4'):"uncertain"}[key])
        if key==ord('m'):save("contact",manual=True)
    cv2.destroyAllWindows()


if __name__=="__main__":main()
