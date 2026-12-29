"""Private live continuation. Score only on the 30-page validation split."""
from launch import A,D,report
import sys,os,random,json,hashlib,shutil,threading,re,tempfile,time
from pathlib import Path
sys.path.insert(0,str(D))
from bridge import yolo_recipe,t,torch,get,write,sha,W
from overlap import keep
import inspect
def measure(k,m,folder,val):
    src=inspect.getsource(t.measure)
    assert 'for split in ("val","test"):' in src and src.count('boxes=[r for r in proposals')==1
    src=src.replace('for split in ("val","test"):','for split in ("val",):')
    if m.get('nms_iou') is not None:
        src=src.replace('boxes=[r for r in proposals','proposals=keep(proposals); boxes=[r for r in proposals')
    ctx=dict(vars(t),keep=keep)
    exec(compile(src,'live_validation','exec'),ctx)
    return ctx['measure'](k,m,folder,dict(val=val))
from PIL import Image
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def origin(key):
    if key=='r0':return t.init_model(),[]
    if key in ['r3-quota','r3-feedback']:
        folder,kind=('confirm/610708/quota','quota') if key=='r3-quota' else ('shift/52027/feedback','feedback')
        src=D/folder
        return get(src/(kind+'_lock.json'))[key],get(src/(key+'_selection.json'))['training_pages'][30:]
    assert re.fullmatch('live-[0-9a-f]{12}',key)
    old=A.parent/key
    return get(old/'winner.json'),get(old/'extended.json')
def matched(pages,model,threshold):
    predictions=t.detector_predictions(model,pages)
    selected={}
    for page in pages:
        items=page['blocks'];left=set(range(len(items)));rows=[]
        for q in sorted(predictions[page['id']],key=lambda v:-v['score']):
            if q['score']<model['threshold']:continue
            j=max(sorted(left),key=lambda a:t.iou_box(q['box'],items[a]['box']),default=None)
            if j is None or t.iou_box(q['box'],items[j]['box'])<threshold:continue
            left.remove(j);rows.append(dict(box=q['box'],label=items[j]['label']))
        selected[page['id']]=rows
    return selected
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.125,0)
    t.OUT=A;t.TEMP=A/'work';t.TEMP.mkdir(exist_ok=True)
    t.MODE='live';t.ENV_PY=A/'paddle-live'
    job=get(A/'input.json')
    assert job['name']==A.name
    hw=t.hardware();report('prepare',11,'GPU 0 核对父模型和训练清单')
    parent,history=origin(job['parent'])
    assert parent['det']['sha256']==job['det'] and parent['ocr']['sha256']==job['ocr']
    for branch,file,h in [('det','path','sha256'),('ocr','checkpoint','sha256'),('ocr','config','config_sha256')]:
        assert sha(parent[branch][file])==parent[branch][h]
    orig=get(t.INITIAL/'public_page_manifest.json')['cold']
    data=get(D/'sheet/train.json');val=data['val']
    assert len(val)==30 and sum(len(p['blocks']) for p in val)==240 and digest(val)==job['validation']
    base={v['id']:v for k,pool in data.items() if k.startswith('pool') for v in pool}
    for p in orig+val+list(base.values()):
        folder=W/'data/pages' if p['id'].startswith('cold-') else D/'sheet'
        p['path']=str(folder/'images'/(p['id']+'.jpg'))
    extra=[base[k] if isinstance(k,str) else k for k in history]
    incoming=[]
    for p in job['pages']:
        key=p['key'];assert re.fullmatch('[a-f0-9]{64}',key)
        im=A/'images'/(key+'.png');label=A/'labels'/(key+'.txt')
        assert sha(im)==p['png'] and sha(label)==p['labels']
        assert Image.open(im).size==tuple(p['size'])
        incoming.append(dict(id=key,path=str(im),sha256=key,blocks=p['blocks'],annotation=p['annotation'],labels=p['labels'],png=p['png']))
    byid={p['sha256']:p for p in extra}
    byid.update({p['sha256']:p for p in incoming})
    train=orig+list(byid.values())
    assert not set(p['sha256'] for p in val)&set(p['sha256'] for p in train)
    assert len(set(p['sha256'] for p in train))==len(train)
    for p in train+val:
        assert Path(p['path']).stem==p['id']
        assert sha(p['path'])==p.get('png',p['sha256'])
    write(A/'extended.json',list(byid.values()))
    seed=20261217
    cfg=dict(seed=seed,det_epochs=16,ocr_epochs=6,ocr_lr=.000015,det_lr=.00032,det_batch=4,ocr_batch=16)
    chain=dict(parent=job['parent'],snapshot=job['snapshot'],inputs=sha(A/'input.json'),hardware=hw,config=cfg,
        scripts={p.name:sha(p) for p in [Path(t.__file__),D/'bridge.py',D/'shift.py',*A.glob('*.py')]},pages=len(train),labels=sum(len(p['blocks']) for p in train),
        dataset=digest([(p['sha256'],p['blocks']) for p in train]))
    write(A/'training.json',chain)
    report('yolo',13,'YOLO 微调 · 0 / 16',pages=len(train),labels=chain['labels'])
    def on_epoch(trainer):
        j=trainer.epoch+1;report('yolo',13+j,f'YOLO 微调 · {j} / 16')
    from ultralytics import YOLO
    old=YOLO.train
    def fit(self,*a,**kw):
        self.add_callback('on_train_epoch_end',on_epoch)
        return old(self,*a,**kw)
    YOLO.train=fit
    with tempfile.TemporaryDirectory(dir=t.TEMP) as scratch:
        t.TEMP=Path(scratch);yolo,_=yolo_recipe()
        det=t.calibrate('update',yolo('update',train,val,Path(parent['det']['path']),16,seed),val)
        tr=t.boxed_rows(train,'train')
        assert len(tr)==chain['labels']
        # Match real detector crops to reviewed training regions, one to one.
        augment=matched(train,parent['det'],.70)
        tr+=t.boxed_rows(train,'predicted',augment)
        # Select OCR by the crop distribution seen at inference. Validation never enters tr.
        dev=t.boxed_rows(val,'val',matched(val,det,.50))
        chain.update(ocr_train_crops=len(tr),ocr_dev_crops=len(dev),selection='best validation accuracy on matched detections',augmentation='parent crops IoU>=0.70')
        write(A/'training.json',chain)
        report('ocr',30,'PP-OCRv5 微调 · 0 / 6')
        stop=threading.Event()
        def follow():
            f=A/'runs/update/train.log';previous=0
            while not stop.wait(1):
                if not f.exists():continue
                steps=re.findall(r'global_step: *(\d+)',f.read_text(errors='ignore'))
                if steps and int(steps[-1])>previous:
                    previous=int(steps[-1]);total=((len(tr)+15)//16)*6
                    report('ocr',30+min(17,int(17*previous/total)),f'PP-OCRv5 微调 · {previous} / {total} 步')
        threading.Thread(target=follow,daemon=True).start()
        try:ocr=t.train('update',tr,dev,Path(parent['ocr']['checkpoint']),6,cfg['ocr_lr'],seed)
        finally:stop.set()
        best_ocr=t.TEMP/'runs/update/best_accuracy.pdparams'
        assert best_ocr.is_file()
        shutil.copyfile(best_ocr,ocr['checkpoint'])
        ocr.update(sha256=sha(best_ocr),selection=chain['selection'])
        write(A/'runs/update/model.json',ocr)
        assert det['init_sha256']==job['det'] and ocr['initialization_sha256']==job['ocr']
        models={'parent':parent,'update':dict(det=det,ocr=ocr),'ocr-only':dict(det=parent['det'],ocr=ocr),'det-only':dict(det=det,ocr=parent['ocr'])}
        models['parent-nms']=dict(parent,nms_iou=.8)
        for key in ['update','ocr-only','det-only']:models[key]['nms_iou']=.8
        if job.get('nms_iou') is not None:parent['nms_iou']=.8
        write(A/'models.json',models)
        scores={};passed=[]
        for i,(k,m) in enumerate(models.items()):
            report('evaluate',48+4*i,'A100 验证 · '+['线上基准','双模型更新','只更新识别器','只更新检测器','旧权重仅去重'][i])
            for src,dst in [(m['det']['path'],A/'page_models'/k/'detector.pt'),(m['ocr']['checkpoint'],A/'runs'/k/'final.pdparams'),(m['ocr']['config'],A/'runs'/k/'training.yml')]:
                dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists():os.link(src,dst)
            q=measure(k,m,A,val)['val']
            assert q['pages']==30 and q['gt']==240
            scores[k]=q;ref=scores['parent']
            if k not in ('parent','parent-nms') and q['map50']>=ref['map50'] and q['ocr_accuracy']>=ref['ocr_accuracy'] and q['latency_p95_ms']<=ref['latency_p95_ms']*1.2 and q['f1']>ref['f1']:passed.append(k)
            write(A/'scores.json',scores)
            report('evaluate',51+4*i,'已评估 '+k,scores=scores)
        if not passed:
            (A/'rejected').touch();return
        best=max(passed,key=lambda k:scores[k]['f1'])
        write(A/'winner.json',models[best]);write(A/'choice.json',dict(best=best,passed=passed))
        report('export',68,'选定候选模型 · '+best,best=best)
if __name__=='__main__':main()
