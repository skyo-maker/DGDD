"""Quick dynamic-batch throughput check for the existing ONNX detector."""

import sys
import time
from pathlib import Path

import numpy as np
import torch  # noqa: F401 - load local CUDA runtime

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'out'/'pydeps_gpu'),str(ROOT/'out'/'pydeps')]
import onnxruntime as ort  # noqa: E402

o=ort.SessionOptions();o.log_severity_level=3;o.intra_op_num_threads=4
s=ort.InferenceSession(str(ROOT/'participant'/'pingpang'/'participant'/'weights'/'ball.onnx'),
                       sess_options=o,providers=['CUDAExecutionProvider'])
for b in [1,4,8,16]:
    x=np.zeros((b,9,288,512),np.float32)
    for _ in range(3):s.run(None,{'input':x})
    t=time.perf_counter()
    for _ in range(20):s.run(None,{'input':x})
    sec=time.perf_counter()-t
    print(b,round(b*20/sec,1),'fps',flush=True)
