"""Experimental spatial table detector with source-group validation."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_table import ROOT, HELD_OUT, SIZE


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True),
                                 nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True))
    def forward(self,x):
        return self.net(x)


class TableMaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=Block(3,24)
        self.e2=Block(24,48)
        self.e3=Block(48,96)
        self.e4=Block(96,128)
        self.d3=Block(128+96,96)
        self.d2=Block(96+48,48)
        self.d1=Block(48+24,24)
        self.out=nn.Conv2d(24,1,1)
        self.pool=nn.MaxPool2d(2)
    def forward(self,x):
        a=self.e1(x)
        b=self.e2(self.pool(a))
        c=self.e3(self.pool(b))
        d=self.e4(self.pool(c))
        z=self.d3(torch.cat([nn.functional.interpolate(d,size=c.shape[-2:],mode='bilinear',align_corners=False),c],1))
        z=self.d2(torch.cat([nn.functional.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        z=self.d1(torch.cat([nn.functional.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.out(z)


class Data(Dataset):
    def __init__(self, images, boxes, augment):
        self.images,self.boxes,self.augment=images,boxes,augment
    def __len__(self):
        return len(self.images)
    def __getitem__(self,i):
        im=self.images[i].astype(np.float32)/255
        box=self.boxes[i].copy()
        if self.augment:
            im=np.clip(im*random.uniform(.7,1.3)+random.uniform(-.1,.1),0,1)
            if random.random()<.5:
                im=im[:,::-1].copy()
                box[0],box[2]=1-box[2],1-box[0]
        mask=np.zeros((SIZE[1],SIZE[0]),np.float32)
        x1,y1,x2,y2=np.rint(box*[SIZE[0],SIZE[1],SIZE[0],SIZE[1]]).astype(int)
        mask[max(0,y1):min(SIZE[1],y2),max(0,x1):min(SIZE[0],x2)]=1
        return torch.from_numpy(im.transpose(2,0,1).copy()),torch.from_numpy(mask[None]),torch.from_numpy(box)


def decode(logit):
    p=torch.sigmoid(logit)
    m=p>.5
    n,w,h=m.shape[0],m.shape[3],m.shape[2]
    out=[]
    for i in range(n):
        yy,xx=torch.where(m[i,0])
        if len(xx):
            out.append(torch.stack([xx.min()/w,yy.min()/h,(xx.max()+1)/w,(yy.max()+1)/h]))
        else:
            out.append(torch.tensor([0.,0.,1.,1.],device=logit.device))
    return torch.stack(out)


def main():
    torch.manual_seed(23)
    random.seed(23)
    data=np.load(ROOT/"dev_pingpang"/"table_frames.npz")
    mask=np.isin(data["groups"],list(HELD_OUT))
    tr=Data(data["images"][~mask],data["boxes"][~mask],True)
    va=Data(data["images"][mask],data["boxes"][mask],False)
    tl=DataLoader(tr,batch_size=32,shuffle=True,num_workers=0)
    vl=DataLoader(va,batch_size=32,shuffle=False,num_workers=0)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=TableMaskNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    best=1e9
    history=[]
    for epoch in range(30):
        net.train()
        train_loss=0.
        for x,y,_ in tl:
            x,y=x.to(device),y.to(device)
            z=net(x)
            bce=nn.functional.binary_cross_entropy_with_logits(z,y)
            p=torch.sigmoid(z)
            dice=1-(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
            loss=bce+dice.mean()
            opt.zero_grad();loss.backward();opt.step()
            train_loss+=float(loss)*len(x)
        sched.step()
        net.eval()
        group_errors={k:[] for k in HELD_OUT}
        idx=0
        with torch.no_grad():
            for x,_,box in vl:
                z=net(x.to(device))
                pred=decode(z).cpu().numpy()
                e=np.max(np.abs((pred-box.numpy())*[1920,1080,1920,1080]),axis=1)
                for val in e:
                    group=str(data["groups"][np.flatnonzero(mask)[idx]])
                    group_errors[group].append(float(val));idx+=1
        errors=[v for values in group_errors.values() for v in values]
        mean=float(np.mean(errors))
        rec={"epoch":epoch+1,"train_loss":round(train_loss/len(tr),4),
             "val_median_px_1080":round(float(np.median(errors)),1),
             "val_p90_px_1080":round(float(np.quantile(errors,.9)),1),
             "by_group_median":{k:round(float(np.median(v)),1) for k,v in group_errors.items()}}
        history.append(rec)
        if mean<best:
            best=mean
            torch.save(net.state_dict(),ROOT/"dev_pingpang"/"table_mask_best.pt")
        if (epoch+1)%5==0 or epoch==0:
            print(rec,flush=True)
    (ROOT/"dev_pingpang"/"table_mask_report.json").write_text(
        json.dumps({"validation_groups":sorted(HELD_OUT),"train_samples":len(tr),
                    "validation_samples":len(va),"history":history},ensure_ascii=False,indent=2),
        encoding="utf-8")


if __name__=='__main__':
    main()
