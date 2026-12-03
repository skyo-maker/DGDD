"""Pretrained visual table localization; bbox supervision from training set only.

Group-disjoint validation and strong spatial/color augmentation prevent learning
the camera position of the handful of source broadcasts.
"""
import argparse
import json
import random
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from torchvision.models import resnet18,ResNet18_Weights

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'out'/'export_deps'),str(ROOT/'out'/'pydeps')]
OUT=ROOT/'dev_pingpang'/'iteration2'
SIZE=(320,192)
HELD={'03','11','20','24'}

class GeometryNet(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        b=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem=nn.Sequential(b.conv1,b.bn1,b.relu,b.maxpool)
        self.e1,self.e2,self.e3,self.e4=b.layer1,b.layer2,b.layer3,b.layer4
        self.p1=nn.Conv2d(64,64,1)
        self.p2=nn.Conv2d(128,64,1)
        self.p3=nn.Conv2d(256,64,1)
        self.p4=nn.Conv2d(512,64,1)
        self.head=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.ReLU(),nn.Conv2d(64,1,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):
        a=self.e1(self.stem((x-self.mean)/self.std));b=self.e2(a);c=self.e3(b);d=self.e4(c)
        interp=lambda z:nn.functional.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(self.p1(a)+interp(self.p2(b))+interp(self.p3(c))+interp(self.p4(d)))

class Data(Dataset):
    def __init__(self,images,boxes,augment):self.images,self.boxes,self.augment=images,boxes,augment
    def __len__(self):return len(self.images)
    def __getitem__(self,i):
        im=cv2.resize(self.images[i],SIZE)
        box=self.boxes[i].copy()*[SIZE[0],SIZE[1],SIZE[0],SIZE[1]]
        if self.augment:
            sx=random.uniform(.65,1.3);sy=sx*random.uniform(.8,1.2)
            tx=SIZE[0]*(1-sx)/2+random.uniform(-.16,.16)*SIZE[0]
            ty=SIZE[1]*(1-sy)/2+random.uniform(-.16,.16)*SIZE[1]
            im=cv2.warpAffine(im,np.float32([[sx,0,tx],[0,sy,ty]]),SIZE,borderMode=cv2.BORDER_REFLECT_101)
            box=box*[sx,sy,sx,sy]+[tx,ty,tx,ty]
            if random.random()<.5:
                im=im[:,::-1].copy();box[0],box[2]=SIZE[0]-box[2],SIZE[0]-box[0]
            hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:,:,0]=(hsv[:,:,0]+random.uniform(-18,18))%180
            hsv[:,:,1]=np.clip(hsv[:,:,1]*random.uniform(.4,1.5),0,255)
            hsv[:,:,2]=np.clip(hsv[:,:,2]*random.uniform(.6,1.4)+random.uniform(-20,20),0,255)
            im=cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2RGB)
            if random.random()<.1:im=np.repeat(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)[:,:,None],3,axis=2)
        box=np.clip(box/[SIZE[0],SIZE[1],SIZE[0],SIZE[1]],0,1).astype(np.float32)
        h,w=SIZE[1]//4,SIZE[0]//4
        x=(np.arange(w)+.5)/w;y=(np.arange(h)+.5)/h
        mask=((x[None,:]>=box[0])&(x[None,:]<=box[2])&(y[:,None]>=box[1])&(y[:,None]<=box[3])).astype(np.float32)
        return torch.from_numpy(im.transpose(2,0,1).copy()).float()/255,torch.from_numpy(mask[None]),torch.from_numpy(box)

def decode(logits):
    result=[]
    for z in logits:
        p=1/(1+np.exp(-np.clip(z[0],-30,30)))
        n,labels,stats,_=cv2.connectedComponentsWithStats((p>.5).astype(np.uint8),8)
        if n<2:result.append([0,0,1,1]);continue
        best=1+np.argmax(stats[1:,4]);xx,yy,w,h,_=stats[best]
        result.append([xx/p.shape[1],yy/p.shape[0],(xx+w)/p.shape[1],(yy+h)/p.shape[0]])
    return np.array(result)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=35);ap.add_argument('--all',action='store_true');ap.add_argument('--seed',type=int,default=2026);args=ap.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(4);cv2.setNumThreads(1)
    data=np.load(ROOT/'dev_pingpang'/'table_frames.npz')
    held=np.isin(data['groups'],list(HELD));train=np.ones(len(held),bool) if args.all else ~held
    tr=Data(data['images'][train],data['boxes'][train],True);va=Data(data['images'][held],data['boxes'][held],False)
    groups=data['groups'][train];weights=np.array([1/sum(groups==g) for g in groups])
    tl=DataLoader(tr,batch_size=24,sampler=WeightedRandomSampler(weights,len(tr),replacement=True),num_workers=0)
    vl=DataLoader(va,batch_size=24,num_workers=0)
    model=GeometryNet(True).cuda()
    head=[p for n,p in model.named_parameters() if n.startswith(('p','head'))]
    body=[p for n,p in model.named_parameters() if not n.startswith(('p','head'))]
    opt=torch.optim.AdamW([{'params':head,'lr':.001},{'params':body,'lr':.00015}],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    scaler=torch.amp.GradScaler('cuda');best=1e9;history=[]
    prefix='geometry_all' if args.all else 'geometry_group'
    for epoch in range(args.epochs):
        model.train();losses=[]
        for x,y,_ in tl:
            x,y=x.cuda(),y.cuda();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z=model(x);p=z.sigmoid()
                bce=nn.functional.binary_cross_entropy_with_logits(z,y)
                dice=1-(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
                loss=bce+dice.mean()
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses.append(loss.item())
        sched.step();model.eval();pred=[];truth=[]
        with torch.no_grad():
            for x,_,box in vl:
                pred.extend(decode(model(x.cuda()).cpu().numpy()));truth.extend(box.numpy())
        err=np.abs((np.array(pred)-truth)*[1920,1080,1920,1080]).max(1)
        rec=dict(epoch=epoch+1,loss=round(np.mean(losses),4),median=round(float(np.median(err)),1),p90=round(float(np.quantile(err,.9)),1),groups={g:round(float(np.median(err[data['groups'][held]==g])),1) for g in sorted(HELD)})
        history.append(rec);print(rec,flush=True)
        if err.mean()<best or args.all:
            best=err.mean();torch.save(model.state_dict(),OUT/(prefix+'.pt'))
        (OUT/(prefix+'.json')).write_text(json.dumps({'held_out':sorted(HELD),'all_training_groups':args.all,'history':history},indent=2))
    model.load_state_dict(torch.load(OUT/(prefix+'.pt'),weights_only=True));model.eval().cpu()
    torch.onnx.export(model,torch.zeros(1,3,SIZE[1],SIZE[0]),str(OUT/(prefix+'.onnx')),input_names=['input'],output_names=['mask'],opset_version=16,dynamo=False)

if __name__=='__main__':main()
