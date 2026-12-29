"""Local model engine. The detector and visual encoder stay frozen. Only CTC output columns are optimized."""
import sys,os,time,json,traceback,base64,io,math,hashlib,random
from pathlib import Path
from features import Encoder,ROOT,CACHE,read,sha
D=ROOT/'defense'
sys.path[:0]=[str(ROOT/'desk/pinned'),str(ROOT),str(ROOT/'desk/online')]
import numpy as np,cv2
from PIL import Image
import paddle
import torch
from ultralytics import YOLO
from overlap import keep
from scorelib import norm,metrics,align,dig
torch.set_num_threads(4);cv2.setNumThreads(1)
assets=ROOT/'desk/assets'
def emit(**kw):print('@@'+json.dumps(kw,ensure_ascii=True),flush=True)
def image(path):return np.asarray(Image.open(path).convert('RGB'))[:,:,::-1].copy()
def crop(im,b):
 x,y,r,d=b
 return im[max(0,y-2):d+2,max(0,x-2):r+2]
def prepare(im):
 width=min(320,math.ceil(48*im.shape[1]/im.shape[0]))
 arr=cv2.resize(im,(width,48)).astype(np.float32).transpose(2,0,1)/255.
 out=np.zeros((3,48,320),np.float32);out[:,:,:width]=(arr-.5)/.5
 return out
class Engine:
 def __init__(self,base='r3-quota'):
  self.base=base
  loc=assets/base
  cfg=read(loc/'export.json')
  assert sha(loc/'detector.pt')==cfg['files']['detector.pt']
  self.tau=cfg['threshold'];self.cache={}
  self.det=YOLO(str(loc/'detector.pt'),task='detect')
  self.gpu=bool(paddle.device.cuda.device_count()) and os.environ.get('LOCAL_CPU')!='1'
  paddle.set_device('gpu:0' if self.gpu else 'cpu')
  self.enc=Encoder(gpu=self.gpu,base=loc)
  self.abc=['']+(assets/'ppocrv5_dict.txt').read_text(encoding='utf8').splitlines()+[' ']
  self.ids={x:i for i,x in enumerate(self.abc)}
  assert self.enc.w.shape[-1]==len(self.abc)
  self.w=torch.from_numpy(self.enc.w);self.b=torch.from_numpy(self.enc.b)
  self.ref=dict(det=cfg['files']['detector.pt'],ocr=cfg['files']['inference.pdiparams'],tau=self.tau,alphabet=sha(assets/'ppocrv5_dict.txt'))
 def encode(self,ims):
  if not ims:return torch.zeros((0,40,120))
  return torch.from_numpy(np.concatenate([self.enc.forward(np.stack([prepare(im) for im in ims[j:j+8]])) for j in range(0,len(ims),8)]))
 def detect(self,im,suppress):
  res=self.det.predict(im,device='cpu',conf=.001,imgsz=768,max_det=36,verbose=False)[0]
  raw=[dict(box=[round(float(x)) for x in b],score=float(s)) for b,s in zip(res.boxes.xyxy.numpy(),res.boxes.conf.numpy()) if b[2]-b[0]>=4 and b[3]-b[1]>=4]
  return keep(raw) if suppress else raw
 def decode(self,x,w,b):
  if not len(x):return []
  conf,seq=(x@w+b).softmax(-1).max(-1);rows=[]
  for a,s in zip(seq.tolist(),conf.tolist()):
   inds=[i for i,j in enumerate(a) if j and (not i or j!=a[i-1])]
   raw=''.join(self.abc[a[i]] for i in inds)
   rows.append((norm(raw),sum(s[i] for i in inds)/max(1,len(inds))))
  return rows
 def model(self,version):
  assert version=='base'
  return self.w,self.b,False
 def predict(self,im,version):
  w,b,sup=self.model(version)
  start=time.perf_counter();a=self.detect(im,sup)
  boxes=[q for q in a if q['score']>=self.tau]
  x=self.encode([crop(im,q['box']) for q in boxes])
  predictions=[dict(**o,prediction=t,confidence=c) for o,(t,c) in zip(boxes,self.decode(x,w,b),strict=True)]
  return dict(ms=(time.perf_counter()-start)*1000,proposals=a,predictions=predictions)
 def bench(self,versions,report=True):
  obs={v:[] for v in versions}
  for v in versions:self.predict(self.vimgs[0],v)
  for j,(p,im) in enumerate(zip(self.val,self.vimgs)):
   for v in versions[::1 if j%2==0 else -1]:
    obs[v].append(dict(id=p['id'],**self.predict(im,v)))
   if report:emit(step='validate',done=j+1,total=len(self.val))
  return {v:dict(metrics=metrics(self.val,q,self.tau)[0],rows=q) for v,q in obs.items()}
