"""Frozen post-release robustness probe. Same 48 evaluation pages; no label access or optimization."""
import sys,os,time,json,hashlib,inspect,tempfile,tarfile
from pathlib import Path
A=Path(__file__).resolve().parent;D=A.parents[1];W=D.parent
sys.path[:0]=[str(W/'code'),str(D/'live_service')]
import trial as t
from trial import sha,write,get
from overlap import keep
import cv2,numpy as np,torch
def main():
    cv2.setNumThreads(1)
    plan=get(A/'stress_plan.json')
    assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['WORKSHEET_GPU'] in ('4','5','6','7')
    torch.cuda.set_per_process_memory_fraction(.10,0)
    assert sha(A/'stress.py')==plan['script'] and sha(D/'reserve/ids.json')==plan['ids']
    assert sha(D/'live_service/overlap.py')==plan['nms'] and sha(t.__file__)==plan['trial']
    t.hardware();t.TEMP=A/'stress_work';t.TEMP.mkdir(exist_ok=True);t.OUT=A/'stress_scores'
    t.ENV_PY=D/'paddle-bound'
    src=inspect.getsource(t.measure)
    assert src.count('for split in ("val","test"):')==1
    src=src.replace('for split in ("val","test"):','for split in ("test",):')
    live=D/'live_jobs/live-462cfb5ebd3b'
    assert sha(live/'models.json')==plan['models']
    def obs(p):
        f=D/'sheet/images'/(p['id']+'.jpg')
        assert sha(f)==p['sha256']
        return dict(id=p['id'],path=str(f))
    ids=list(map(obs,get(D/'reserve/ids.json')))
    val=list(map(obs,get(D/'sheet/train.json')['val'][:6]))
    test=[];conditions=['original','shade','blur','resolution']
    with tempfile.TemporaryDirectory(dir=t.TEMP) as tmp:
        for condition in conditions:
            for p in ids:
                im=cv2.imread(p['path']);assert im.shape==(768,768,3)
                if condition=='original':
                    test.append(p);continue
                fname=Path(tmp)/(condition+'-'+p['id']+'.png')
                if condition=='shade':
                    z=np.rint(im.astype(np.float32)*np.linspace(.5,.9,768,dtype=np.float32)[None,:,None]).astype(np.uint8)
                if condition=='blur':
                    z=cv2.GaussianBlur(im,(11,11),1.5)
                if condition=='resolution':
                    small=cv2.resize(im,(384,384),interpolation=cv2.INTER_AREA)
                    ok,data=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,45]);assert ok
                    z=cv2.resize(cv2.imdecode(data,cv2.IMREAD_COLOR),(768,768),interpolation=cv2.INTER_LINEAR)
                assert cv2.imwrite(str(fname),z)
                test.append(dict(id=condition+'-'+p['id'],path=str(fname)))
        manifest=[dict(id=p['id'],sha256=sha(p['path'])) for p in test]
        write(t.OUT/'inputs.json',manifest)
        for k in ['parent','parent-nms','ocr-only']:
            m=get(live/'models.json')[k]
            body=src
            if m.get('nms_iou'):
                body=src.replace('boxes=[r for r in proposals','proposals=keep(proposals); boxes=[r for r in proposals')
            ctx=dict(vars(t),metrics=lambda *x:{},page_counts=lambda *x:{},record=lambda *a,**kw:None,keep=keep)
            exec(compile(body,'stress','exec'),ctx)
            rep=ctx['measure'](k,m,live,dict(val=val,test=test))
            dst=t.OUT/k
            write(dst/'receipt.json',dict(model=rep,images=sha(t.OUT/'inputs.json'),gpu=os.environ['CUDA_VISIBLE_DEVICES'],conditions=conditions,cv2=cv2.__version__,plan=sha(A/'stress_plan.json'),result=sha(dst/'test.json')))
            print('STRESS',k,time.ctime(),flush=True)
    with tarfile.open(A/'stress.tgz','w:gz') as z:
        for f in t.OUT.rglob('*.json'):z.add(f,arcname=f.relative_to(A))
    print('STRESS SHA256',sha(A/'stress.tgz'))
if __name__=='__main__':main()
