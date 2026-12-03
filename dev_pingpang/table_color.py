"""Unsupervised color and shape proposals for the table top, for evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT=Path(__file__).resolve().parents[1]


def detect(frame):
    height,width=frame.shape[:2]
    small=cv2.resize(frame,(320,180))
    lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB)
    pixel=lab.reshape(-1,3).astype(np.float32)
    cv2.setRNGSeed(42)
    _,labels,centers=cv2.kmeans(pixel,10,None,
        (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,12,1),1,
        cv2.KMEANS_PP_CENTERS)
    labmap=labels.reshape(180,320)
    found=[]
    for cluster in range(10):
        mask=(labmap==cluster).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT,(5,3)))
        n,cc,stats,cents=cv2.connectedComponentsWithStats(mask,8)
        for i in range(1,n):
            x,y,w,h,area=stats[i]
            ratio=w/max(1,h)
            box_area=w*h
            cx=(x+w/2)/320;cy=(y+h/2)/180
            if not (w>=38 and 5<=h<=75 and 1.4<=ratio<=14 and
                    .15<=cx<=.85 and .25<=cy<=.8 and area/box_area>.4):
                continue
            score=(area/box_area)*min(w/100,3)*min(h/15,2)
            score*=max(.2,1-abs(cx-.5)*1.5)
            score*=max(.2,1-abs(cy-.55)*1.2)
            found.append((score,(x/320*width,y/180*height,
                                 (x+w)/320*width,(y+h)/180*height)))
    return sorted(found,key=lambda p:-p[0])


def main():
    report=[];images=[]
    for group in sorted((ROOT/"pp_train_data"/"rallies_videos").iterdir()):
        if not group.is_dir():continue
        path=next((ROOT/"pp_train_data"/"annotations"/group.name).glob('*.json'))
        doc=json.loads(path.read_text(encoding='utf8'))
        cap=cv2.VideoCapture(str(ROOT/"pp_train_data"/doc['video_path']))
        ok,frame=cap.read();cap.release()
        if not ok:raise RuntimeError(path)
        pred=detect(frame)
        gt=[b for a in doc['frames'][0]['annotations'] if a['label']=='table'
            for b in a['bbox_xyxy']]
        rec={'group':group.name,'video_id':doc['video_id'],
             'predictions':[{'score':float(s),'bbox':list(map(float,b))} for s,b in pred[:5]],
             'gt':gt[0] if gt else None}
        report.append(rec)
        img=cv2.resize(frame,(320,180))
        if gt:
            b=[int(gt[0][j]*[320/doc['frame_width'],180/doc['frame_height']][j%2]) for j in range(4)]
            cv2.rectangle(img,(b[0],b[1]),(b[2],b[3]),(255,0,255),2)
        if pred:
            bb=pred[0][1]
            b=[int(bb[j]*[320/doc['frame_width'],180/doc['frame_height']][j%2]) for j in range(4)]
            cv2.rectangle(img,(b[0],b[1]),(b[2],b[3]),(0,255,255),2)
        cv2.putText(img,group.name,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
        images.append(img)
    (ROOT/"dev_pingpang"/"table_color_report.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    cv2.imwrite(str(ROOT/"dev_pingpang"/"table_color_montage.jpg"),
                np.vstack([np.hstack(images[i:i+5]) for i in range(0,len(images),5)]))


if __name__=='__main__':main()
