"""Split the exported PP-OCRv5 PIR graph immediately before the original CTC classifier."""
from pathlib import Path
import numpy as np,json,hashlib,struct,copy,os
ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/'desk/assets/live-462cfb5ebd3b'
CACHE=Path.home()/'.local/share/szu-page-defense'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def load_head(params):
 # Paddle serialized tensors have one LoD header and protobuf type/shape descriptor each.
 arrays=[]
 with params.open('rb') as f:
  while h:=f.read(20):
   assert h[:16]==bytes(16)
   meta=f.read(struct.unpack('<i',h[16:])[0]);assert meta[:2]==bytes([8,5])
   j=2;ds=[]
   while j<len(meta):
    assert meta[j]==16;j+=1;shift=0;n=0
    while True:
     n|=(meta[j]&127)<<shift;j+=1
     if meta[j-1]<128:break
     shift+=7
    ds.append(n)
   size=int(np.prod(ds))*4
   if 18385 in ds:arrays.append(np.frombuffer(f.read(size),dtype='<f4').reshape(ds).copy())
   else:f.seek(size,1)
 b,w=arrays;assert w.shape==(120,18385) and b.shape==(18385,)
 return w,b
class Encoder:
 def __init__(self,gpu=True,base=ASSET):
  import paddle.inference as infer
  CACHE.mkdir(parents=True,exist_ok=True)
  self.gpu=gpu;self.params=base/'inference.pdiparams';self.json=base/'inference.json'
  cfg=read(base/'export.json')['files']
  for f in (self.params,self.json):assert sha(f)==cfg[f.name]
  self.w,self.b=load_head(self.params)
  pir=read(self.json);ops=pir['program']['regions'][0]['blocks'][0]['ops']
  assert [a['#'] for a in ops[-4:]]==['1.matmul','1.add','1.softmax','1.fetch']
  fetch=copy.deepcopy(ops[-1]);fetch['I']=[ops[-4]['I'][0]];fetch['O'][0]['TT']=ops[-5]['O'][0]['TT']
  assert fetch['O'][0]['TT']['D'][1]==[-1,40,120]
  ops[-4:]=[fetch]
  self.path=CACHE/('features-'+base.name+'.json')
  self.path.write_text(json.dumps(pir),encoding='utf8')
  self.forward=self.engine(infer,self.path)
 def engine(self,infer,graph):
  cfg=infer.Config(str(graph),str(self.params))
  if self.gpu:cfg.enable_use_gpu(256,0)
  else:cfg.disable_gpu();cfg.set_cpu_math_library_num_threads(4);cfg.enable_mkldnn()
  cfg.disable_glog_info()
  eng=infer.create_predictor(cfg)
  x=eng.get_input_handle(eng.get_input_names()[0]);o=eng.get_output_handle(eng.get_output_names()[0])
  def compute(arr):
   x.reshape(list(arr.shape));x.copy_from_cpu(np.ascontiguousarray(arr));eng.run();return o.copy_to_cpu()
  return compute
 def test(self):
  import paddle.inference as infer
  x=np.random.default_rng(10).normal(size=(2,3,48,320)).astype('float32')
  a=self.forward(x);b=self.engine(infer,self.json)(x)
  c=a@self.w+self.b
  p=np.exp(c-c.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
  return a.shape,b.shape,abs(p-b).max(),(p.argmax(-1)==b.argmax(-1)).mean()
