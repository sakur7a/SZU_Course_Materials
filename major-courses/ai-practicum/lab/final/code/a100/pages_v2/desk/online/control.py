"""Single-worker, loopback-only orchestration for the classroom deployment."""
from pathlib import Path
import os,re,sys,time,threading,subprocess as sp,shutil,json,uuid,tarfile,traceback
from fastapi import HTTPException,Request
from loop.common import sha,digest,read,write,now
from loop.inference import registry
from loop.assets import snapshot
from loop.service import gate
from PIL import Image
D=Path(__file__).resolve().parents[1];V=D.parent;R=D/'runtime';J=R/'training'
BASE='/home/course/course/runner/ai_loop'
SSH=['-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=4','-o','ClearAllForwardings=yes']
def linux(p):return '/mnt/'+p.drive[0].lower()+'/'+p.as_posix()[3:]
def execute(cmd,log,callback=None,timeout=300):
    with log.open('a',encoding='utf8') as file:
        proc=sp.Popen(cmd,stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=sp.STDOUT,encoding='utf8',errors='replace',creationflags=getattr(sp,'CREATE_NO_WINDOW',0))
        timer=threading.Timer(timeout,lambda:proc.kill() if proc.poll() is None else None);timer.start()
        try:
            for line in proc.stdout:
                file.write(line);file.flush()
                if callback and line.startswith('@@'):callback(**json.loads(line[2:]))
            if proc.wait():raise RuntimeError('执行失败，请检查本机训练日志 '+log.name)
        finally:
            timer.cancel()
            if proc.poll() is None:proc.kill();proc.wait()
def install(app,studio,publish,lock):
    store=app.state.store
    app.state.metric_pair=metric_pair
    J.mkdir(exist_ok=True)
    mutex=threading.Lock()
    latest=J/'latest.json'
    def current():return read(latest) if latest.exists() else dict(state='idle',percent=0,message='等待已审校样本')
    previous=current()
    if previous['state']=='running':
        previous.update(state='interrupted',message='服务曾重启，未继续发布。请检查远端任务后重试。')
        write(latest,previous);write(J/previous['job']/'status.json',previous)
    @app.get('/training')
    def status():return current()
    @app.post('/training/start',status_code=202)
    def start(request:Request):
        if request.headers.get('host') not in ('127.0.0.1:18320','localhost:18320') or request.headers.get('x-training')!='local' or request.headers.get('origin') not in (None,'http://127.0.0.1:18320','http://localhost:18320'):
            raise HTTPException(403,'请在本机审校台启动训练')
        if not mutex.acquire(False):raise HTTPException(409,'已有训练任务在运行')
        try:
            with lock:
                parent=store.active_version();reg=registry(parent)
                with store.connect() as db:seq=db.execute('select max(id) from deployments').fetchone()[0]
            prior=current()
            # One-time migration of the already evaluated candidate. Require the same
            # parent and dataset, re-check hashes and acceptance on labserver.
            resume=(prior.get('state')=='rejected' and prior.get('stage')=='gate' and prior.get('candidate',{}).get('device','').startswith('WSL') and prior.get('parent')==parent and prior.get('best'))
            name=prior['job'] if resume else 'live-'+uuid.uuid4().hex[:12]
            path=J/name;path.mkdir(exist_ok=bool(resume))
            if resume:write(path/'previous_cpu_gate.json',prior,immutable=True)
            info=dict(state='running',job=name,parent=parent,started=now(),gpu=0)
            def update(**fields):
                info.update(fields,updated=now())
                write(path/'status.json',info);write(latest,info)
                with (path/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
            update(stage='snapshot',percent=2,message='正在通过 Label Studio 导出已完成的审校')
            def work():
                try:
                    with lock:result=snapshot(studio(),store,R)
                    update(snapshot=result['dataset'],exported=result['pages'],queue=result['queue'])
                    if resume:
                        if prior['snapshot']!=result['dataset']:raise ValueError('数据已变化，请重新启动训练')
                        update(**{k:prior[k] for k in ('added','boxes','labels','pages','scores','best','observations','peak','minimum_free','uuid')},resumed=True,original_start=prior['started'])
                        release(path,reg,seq,prior,update,publish)
                    else:train(path,reg,seq,result,update,publish)
                except Exception as exc:
                    (path/'error.log').write_text(traceback.format_exc(),encoding='utf8')
                    msg=exc.detail if isinstance(exc,HTTPException) else str(exc) if isinstance(exc,(ValueError,RuntimeError)) else '任务未完成，请检查本机任务日志'
                    update(state='failed',message=str(msg)[:200])
                finally:mutex.release()
            threading.Thread(target=work,name=name,daemon=True).start()
            return dict(job=name,parent=parent)
        except Exception:
            mutex.release();raise
def train(path,reg,seq,result,update,publish):
    name=path.name;parent=reg['version'];snap=result['dataset'];src=R/'exports'/snap
    old=reg if parent.startswith('live-') else read(D/'assets'/parent/'export.json') if parent!='r0' else {}
    data=read(src/'manifest.json')
    assert data['id']==snap==digest({k:v for k,v in data.items() if k not in ('raw','id')})
    old_keys=reg.get('reviews',{})
    new_keys=dict(old_keys)
    pages=[];bundle=path/'bundle'
    for sub in ('images','labels'):(bundle/sub).mkdir(parents=True)
    valid=read(D/'validation/dev.json')
    frozen=set(read(D/'state/holdout.json'))
    alphabet=set((D/'assets/ppocrv5_dict.txt').read_text(encoding='utf8').splitlines())
    data_by_id={v['external_id']:v for v in read(src/'annotations.json')['annotations']}
    for v in data['records']:
        key=v['original_sha256'];stamp=v['annotation_sha256']
        if key in frozen:raise ValueError('验证或测试页面不能用于训练')
        if old_keys.get(key)==stamp:continue
        b=data_by_id[key]['boxes'];assert digest(b)==stamp
        if not b or any(not x['text'] or any(z in x['text'] for z in '\r\n\t') for x in b):raise ValueError('请先补齐任务 '+str(v['task'])+' 的每一条转写。')
        for box in b:
            text=box['text']
            if len(text)>25 or set(text)-alphabet or len(text)+sum(a==c for a,c in zip(text,text[1:]))>40:
                raise ValueError(f"任务 {v['task']} 的转写超过长度上限或含字典外字符，请核对后再训练。")
        im=src/'yolo/images'/(key+'.png');label=src/'yolo/labels'/(key+'.txt')
        assert sha(im)==v['render_sha256'] and sha(label)==v['label_sha256']
        with Image.open(im) as pic:size=pic.size
        blocks=[]
        for x in b:
            box=[round(k) for k in x['xyxy']]
            if box[2]-box[0]<2 or box[3]-box[1]<2:raise ValueError('标注框过小，需重新审校')
            blocks.append(dict(box=box,label=x['text']))
        for f in (im,label):shutil.copyfile(f,bundle/f.parent.name/f.name)
        new_keys[key]=stamp
        pages.append(dict(key=key,png=sha(im),labels=sha(label),size=size,blocks=blocks,annotation=stamp,task=v['task'],source=v['source']))
    if not pages:
        update(state='unchanged',percent=100,message='当前模型已使用这些修订，没有新增标注。');return
    job=dict(name=name,nms_iou=reg.get('nms_iou'),parent=parent,snapshot=snap,pages=pages,validation=digest(valid),det=reg['detector']['sha256'],ocr=old.get('source_model','4ca070b2f8b675795658e1a660dd3fd387a0e562632439b736eb2183b194ea2e'))
    write(bundle/'input.json',job)
    for file in ('launch.py','train_live.py','overlap.py'):shutil.copyfile(D/'online'/file,bundle/file)
    remote=BASE+'/pages_v2/live_jobs/'+name
    update(stage='transfer',percent=6,message='同步修订数据到 labserver',added=len(pages),boxes=sum(len(p['blocks']) for p in pages))
    log=path/'train.log'
    execute(['ssh',*SSH,'labserver','umask 077; mkdir -p '+remote.rsplit('/',1)[0]+' && mkdir '+remote],log)
    execute(['scp','-q',*SSH,'-r',*[str(p) for p in bundle.iterdir()],'labserver:'+remote+'/'],log)
    update(stage='waiting',percent=9,message='检查物理 GPU 0 的显存余量')
    signals={}
    def on_remote(**fields):signals.update(fields);update(**fields)
    cmd='set -e; umask 077; cd '+BASE+'; source env.sh; cd pages_v2; python -u live_jobs/'+name+'/launch.py'
    execute(['ssh',*SSH,'labserver',cmd],log,on_remote,timeout=4800)
    if not signals.get('observations') or signals.get('gpu')!=0:raise ValueError('物理卡核验失败')
    if not signals.get('best'):
        if len(signals.get('scores',{}))!=5:raise ValueError('验证结果不完整')
        update(state='rejected',percent=100,message='A100 验证未达标，保留 '+parent);return
    release(path,reg,seq,signals,update,publish)

def metrics(v,signature):
    return dict(v,split='val',device='labserver A100',summary=signature,coverage={'missing_pages':[]},failed_pages=0,
                latency_p95_ms=v.get('latency_p95_ms',v.get('p95')),ocr_accuracy=v.get('ocr_accuracy',v.get('ocr')))
def metric_pair(version,current):
    signature=digest(read(D/'validation/dev.json'))
    def entry(k):
        if k.startswith('live-'):return registry(k)['validation']
        ref=read(V/'shift/gate.json')
        x={'r0':ref['reference'],'r3-feedback':ref['selected']['metrics'],'r3-quota':read(V/'confirm/quota_gate.json')['selected']['metrics']}
        return metrics(x[k],signature)
    if version.startswith('live-') and registry(version)['parent']==current:
        rec=registry(version)
        return rec['validation'],rec['parent_validation']
    return entry(version),entry(current) if current else None
def release(path,reg,seq,signals,update,publish):
    name=path.name;parent=reg['version'];job=read(path/'bundle/input.json')
    assert re.fullmatch('live-[0-9a-f]{12}',name) and job['parent']==parent and job['name']==name
    update(stage='gate',percent=82,message='在 labserver 核验权重、版本与 A100 验证结果')
    result={}
    execute(['ssh',*SSH,'labserver','set -e; cd '+BASE+'; source env.sh; cd pages_v2; python live_service/serve_gpu.py '+name],path/'server.log',lambda **kw:result.update(kw))
    rec=result['receipt']
    assert rec['version']==name and rec['device']==0 and rec['parent']==parent and rec['inputs']==sha(path/'bundle/input.json')
    assert rec['validation']==job['validation']==digest(read(D/'validation/dev.json'))
    assert rec['scores']==signals['scores'] and rec['best']==signals['best']
    write(path/'server.json',rec,immutable=True)
    current=metrics(rec['scores']['parent'],rec['validation'])
    selected=metrics(rec['scores'][rec['best']],rec['validation'])
    gate(selected,current)
    assert selected['f1']>current['f1']
    reviews=dict(reg.get('reviews',{}))
    reviews.update({p['key']:p['annotation'] for p in job['pages']})
    item=dict(version=name,model_id=rec['model_id'],dataset_id=rec['data_id'],parent=parent,snapshot=rec['snapshot'],reviews=reviews,
              source_model=rec['source_model'],detector={'sha256':rec['detector']},threshold=rec['threshold'],nms_iou=rec['nms_iou'],
              validation=selected,parent_validation=current,backend='labserver/gpu0',receipt=digest(rec))
    item['id']=digest(item)
    write(D/'state/models'/(name+'.json'),item,immutable=True)
    update(stage='publish',percent=93,message='GPU 0 试识别，检查检测器和识别器所在设备',baseline=current,candidate=selected)
    publish(name,parent,seq)
    update(state='published',stage='done',percent=100,message='已通过 A100 准入并上线 '+name)
