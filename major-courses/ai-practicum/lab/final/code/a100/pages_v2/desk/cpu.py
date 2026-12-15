"""Local worksheet inference on two 768px layouts. Model files checked before use. No training."""
from pathlib import Path
import os,sys,io,base64,time,json,traceback,math
D=Path(__file__).resolve().parent
os.environ.update(WORKSHEET_EXPERIMENT_DIR=str(D),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',
    NO_ALBUMENTATIONS_UPDATE='1',YOLO_CONFIG_DIR=str(D/'runtime/ultralytics'),YOLO_OFFLINE='True',MKL_NUM_THREADS='3')
import numpy as np,cv2,torch
torch.set_num_threads(3);cv2.setNumThreads(1)
from PIL import Image
sys.path.insert(0,str(D/'pinned'))
import ultralytics
assert ultralytics.__version__=='8.4.0',ultralytics.__version__
from ultralytics import YOLO
from loop.common import read,sha,digest,write
from loop.graph import static_runner
from loop.inference import registry,normalize
class Static:
    def __init__(self,m):
        assert digest({k:v for k,v in m.items() if k!='id'})==m['id']
        self.threshold=m['threshold'];self.version=m['version']
        for k in ('detector','recognizer','dictionary','config'):
            assert sha(D/m[k]['path'])==m[k]['sha256']
        p=(D/m['recognizer']['path']).parent
        assert sha(p/'inference.json')==m['graph']
        self.ocr=static_runner(p)
        self.det=YOLO(str(D/m['detector']['path']),task='detect')
        with (D/m['dictionary']['path']).open('rb') as f:self.abc=['']+[row.decode('utf8').rstrip('\r\n') for row in f]+[' ']
    def prepare(self,im):
        frame=np.asarray(im)[:,:,::-1].copy()
        width=min(320,math.ceil(48*frame.shape[1]/frame.shape[0]))
        x=cv2.resize(frame,(width,48)).astype(np.float32).transpose(2,0,1)/255.
        y=np.zeros((3,48,320),np.float32);y[:,:,:width]=(x-.5)/.5
        return y
    def predict(self,im):
        im=im.convert('RGB')
        res=self.det.predict(im,device='cpu',conf=.001,imgsz=768,max_det=36,verbose=False)[0]
        candidates=[];rows=[];crops=[]
        for b,s in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy()):
            if b[2]-b[0]<4 or b[3]-b[1]<4:continue
            x,y,r,d=[round(float(v)) for v in b];candidates.append(dict(box=[x,y,r,d],score=float(s)))
            if s<self.threshold:continue
            rows.append(dict(xyxy=[x,y,r,d],score=float(s)))
            crops.append(self.prepare(im.crop((max(0,x-2),max(0,y-2),min(im.width,r+2),min(im.height,d+2)))))
        if crops:
            scores=self.ocr(np.stack(crops))
            assert scores.shape[-1]==len(self.abc),(scores.shape,len(self.abc))
            for out,probs in zip(rows,scores,strict=True):
                seq=probs.argmax(-1);ix=[j for j,c in enumerate(seq) if c and (j==0 or seq[j-1]!=c)]
                text=''.join(self.abc[seq[j]] for j in ix)
                out.update(raw_text=text,text=normalize(text),ocr_score=float(probs.max(-1)[ix].mean()) if ix else 0.)
        return rows,candidates
def validate(name):
    sys.path.insert(0,str(D.parent))
    from scorelib import metrics
    root=D/'validation';val=read(root/'dev.json')
    p=root/(name+'.json')
    net=Static(read(p))
    def one(r):
        path=D.parent/'sheet/images'/(r['id']+'.jpg')
        assert sha(path)==r['sha256']
        start=time.perf_counter()
        with Image.open(path) as im:rows,cand=net.predict(im)
        return dict(id=r['id'],ms=(time.perf_counter()-start)*1000,proposals=cand,
           predictions=[dict(box=a['xyxy'],score=a['score'],prediction=a['text'],confidence=a['ocr_score']) for a in rows])
    for page in val[:6]:one(page)
    obs=[one(r) for r in val]
    m,_,_=metrics(val,obs,net.threshold)
    print('validated',name,m,flush=True)
    write(root/(name+'-page.json'),dict(data=sha(root/'dev.json'),model=sha(p),version=name,code=sha(Path(__file__)),metrics=m,rows=obs))
def serve():
    nets={}
    print('@'+json.dumps('ready'),flush=True)
    for line in sys.stdin:
        try:
            req=json.loads(line);version=req['version']
            if version not in nets:nets[version]=Static(registry(version))
            im=Image.open(io.BytesIO(base64.b64decode(req['data']))) if 'data' in req else Image.open(D/'state/candidate.jpg')
            with im:rows,_=nets[version].predict(im)
            rows.sort(key=lambda r:(r['xyxy'][1]//64,r['xyxy'][0]))
            print('@'+json.dumps(dict(regions=rows)),flush=True)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            print('@'+json.dumps({'error':str(error)}),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='validate':
        for version in sys.argv[2:]:validate(version)
    else:serve()
