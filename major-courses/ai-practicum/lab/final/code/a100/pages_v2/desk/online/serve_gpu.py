"""Labserver inference and release attestation. JSON over a private SSH channel."""
import sys,os,json,hashlib,subprocess as sp,base64,tempfile,select,time,traceback,re,signal
from pathlib import Path
A=Path(__file__).resolve().parent;D=A.parent;W=D.parent
sys.path.insert(0,str(W/'code'))
from overlap import keep
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def jobdir(key):
    if not re.fullmatch('live-[0-9a-f]{12}',key):raise ValueError('bad version')
    return D/'live_jobs'/key
def device():
    uid,kind,free=sp.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12).strip().split(', ')
    assert 'A100' in kind and int(free)>=6000 and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    return uid
def attestation(key):
    path=jobdir(key)
    plan=read(path/'input.json');train=read(path/'training.json')
    assert plan['name']==key and sha(path/'input.json')==train['inputs'] and plan['snapshot']==train['snapshot']
    assert train['hardware']['device']=='0'
    val=read(D/'sheet/train.json')['val']
    assert len(val)==30 and sum(len(q['blocks']) for q in val)==240 and plan['validation']==digest(val)
    assert sha(path/'overlap.py')==train['scripts']['overlap.py']==sha(A/'overlap.py')
    for f in ('train_live.py','launch.py'):assert sha(path/f)==train['scripts'][f]
    scores=read(path/'scores.json');ref=scores['parent'];selection=read(path/'choice.json')
    keys=[]
    for arm,q in scores.items():
        obs=read(path/arm/'val.json')
        assert q['pages']==30 and q['gt']==240 and [p['id'] for p in obs]==[p['id'] for p in val]
        for k in ['tp','pred','gt','extra','wrong','miss']:assert sum(row[k] for row in obs)==q[k]
        assert q['f1']==2*q['tp']/(q['pred']+q['gt']) and q['ocr_accuracy']==q['tp']/(q['wrong']+q['tp'])
        if arm in ('update','det-only','ocr-only') and q['map50']>=ref['map50'] and q['ocr_accuracy']>=ref['ocr_accuracy'] and 0<q['latency_p95_ms']<=1.2*ref['latency_p95_ms'] and q['f1']>ref['f1']:keys.append(arm)
    winner=max(keys,key=lambda k:scores[k]['f1'])
    assert winner==selection['best']
    m=read(path/'winner.json');models=read(path/'models.json')
    assert m==models[winner] and m['nms_iou']==.8
    assert models['parent']['det']['sha256']==plan['det'] and models['parent']['ocr']['sha256']==plan['ocr']
    assert models['update']['det']['init_sha256']==plan['det'] and models['update']['ocr']['initialization_sha256']==plan['ocr']
    for model in [m,models['parent']]:
        for part,k,tag in [('det','path','sha256'),('ocr','checkpoint','sha256'),('ocr','config','config_sha256')]:
            assert sha(model[part][k])==model[part][tag]
    result=dict(version=key,model_id=sha(path/'winner.json'),inputs=train['inputs'],data_id=train['dataset'],parent=plan['parent'],snapshot=plan['snapshot'],threshold=m['det']['threshold'],source_model=m['ocr']['sha256'],detector=m['det']['sha256'],best=winner,validation=plan['validation'],scores=scores,nms_iou=.8,device=0)
    return result
def get_model(key):
    if key=='r0':return t.init_model()
    if key in ['r3-quota','r3-feedback']:
        path=D/('confirm/610708/quota/quota_lock.json' if key=='r3-quota' else 'shift/52027/feedback/feedback_lock.json')
        return read(path)[key]
    record=attestation(key)
    return read(jobdir(key)/'winner.json')
def end():
    global proc,model,active
    active=None;model=None
    if proc:
        try:proc.stdin.close();proc.wait(timeout=6)
        except Exception:proc.kill();proc.wait()
        proc=None
    import gc
    gc.collect();torch.cuda.empty_cache()
def load(key):
    global proc,model,active,info
    end()
    info=get_model(key)
    assert sha(info['det']['path'])==info['det']['sha256'] and sha(info['ocr']['checkpoint'])==info['ocr']['sha256']
    assert sha(info['ocr']['config'])==info['ocr']['config_sha256']
    model=YOLO(info['det']['path'],task='detect')
    req=tmp/'request.json'
    req.write_text(json.dumps(dict(config=info['ocr']['config'],checkpoint=info['ocr']['checkpoint'],lite=False)))
    proc=sp.Popen([str(W/'paddle-python'),'-u',str(W/'code/trial.py'),'audit_ocr',str(req)],stdin=sp.PIPE,stdout=sp.PIPE,text=True)
    if t.reply(proc)!='OK':raise RuntimeError('OCR worker failed')
    active=key
def predict(req):
    uid=device()
    if active!=req['version']:load(req['version'])
    assert info['det']['sha256']==req['det'] and info['ocr']['sha256']==req['ocr']
    sample=tmp/'image.png'
    if req.get('data'):sample.write_bytes(base64.b64decode(req['data'],validate=True))
    else:sample=D/'sheet/images/v2-pool1-001.jpg'
    try:
        res=model.predict(str(sample),imgsz=768,device=0,conf=.001,max_det=36,verbose=False)[0]
        boxes=[dict(box=[round(float(x)) for x in b],score=float(s)) for b,s in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy()) if b[2]-b[0]>=4 and b[3]-b[1]>=4]
        if info.get('nms_iou'):boxes=keep(boxes)
        boxes=[p for p in boxes if p['score']>=info['det']['threshold']]
        proc.stdin.write(json.dumps([str(sample),[x['box'] for x in boxes]])+'\n');proc.stdin.flush()
        values=json.loads(t.reply(proc))
        rows=[dict(xyxy=p['box'],score=p['score'],text=v,raw_text=v,ocr_score=c) for p,(v,c) in zip(boxes,values,strict=True)]
        ids={os.getpid(),proc.pid}
        devices={}
        for line in sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=12).splitlines():
            u,pid=line.split(', ')
            if int(pid) in ids:devices[int(pid)]=u
        if set(devices)!=ids or set(devices.values())!={uid}:raise RuntimeError('physical device mismatch')
        if not req.get('data') and rows and active.startswith('live-'):
            stamp=attestation(active)
            stamp.update(health='passed',gpu_uuid=uid,checked=time.time())
            dest=jobdir(active)/'server_release.json'
            pending=tmp/'receipt.json';pending.write_text(json.dumps(stamp));pending.replace(dest)
        return dict(version=active,regions=sorted(rows,key=lambda r:(r['xyxy'][1]//64,r['xyxy'][0])),device=0,gpu_uuid=uid,processes=sorted(ids),ocr=info['ocr']['sha256'],det=info['det']['sha256'])
    finally:
        if sample.parent==tmp:sample.unlink(missing_ok=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        print('@@'+json.dumps(dict(receipt=attestation(sys.argv[1]))),flush=True);sys.exit()
    device()
    import trial as t,torch
    from ultralytics import YOLO
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.10,0)
    proc=model=active=None
    with tempfile.TemporaryDirectory(dir=A) as folder:
        tmp=Path(folder)
        try:
            print('@'+json.dumps('ready'),flush=True)
            while select.select([sys.stdin],[],[],180)[0]:
                line=sys.stdin.readline()
                if not line:break
                try:reply=predict(json.loads(line))
                except Exception:
                    traceback.print_exc();end();reply=dict(error='GPU 0 推理失败，请检查 labserver 日志')
                print('@'+json.dumps(reply),flush=True)
        finally:end()
