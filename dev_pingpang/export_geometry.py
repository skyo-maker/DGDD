import sys
from train_geometry import ROOT,OUT,SIZE,GeometryNet
sys.path[:0]=[str(ROOT/'out'/'export_deps')]
import torch
import onnx

for name in ['geometry_group','geometry_all']:
    net=GeometryNet().eval()
    net.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
    torch.onnx.export(net,torch.zeros(1,3,SIZE[1],SIZE[0]),str(OUT/(name+'.onnx')),input_names=['input'],output_names=['mask'],opset_version=16,dynamo=False)
    onnx.checker.check_model(onnx.load(OUT/(name+'.onnx')))
    print(name,'exported and checked',flush=True)
