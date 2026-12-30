"""Run the reference postprocessor on a local YOLO11 ONNX export."""
import sys,json
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
from benchmark import measure

model,photo=sys.argv[1:]
session=ort.InferenceSession(model,providers=['CPUExecutionProvider'])
with Image.open(photo) as img:
    rgb=ImageOps.exif_transpose(img).convert('RGB')
    frame=ImageOps.pad(rgb,(640,640),method=Image.Resampling.BILINEAR,color=(114,114,114))
tensor=np.asarray(frame,dtype=np.float32).transpose(2,0,1)[None]/255
out=session.run(None,{session.get_inputs()[0].name:tensor})[0]
if out.shape!=(1,8,8400):
    raise ValueError(f'Expected raw 4-class YOLO output [1,8,8400], got {out.shape}')
rows=[]
for r in out[0].T:
    label=int(r[4:].argmax())
    score=float(r[4+label])
    if score>=.25:
        x,y,w,h=map(float,r[:4])
        rows.append((x-w/2,y-h/2,x+w/2,y+h/2,score,label))
from benchmark import nms
print(json.dumps({'confidence':.25,'iou':.5,'photo_nms':measure(nms,rows)},indent=2))
