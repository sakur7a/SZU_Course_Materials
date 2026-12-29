"""Local HTTP UI, durable feedback, deployment gates, and LS prediction backend."""
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from PIL import Image, ImageOps, UnidentifiedImageError

from .common import EXP, STATE, read, digest, sha, write
from .store import Store
from .labelstudio import LabelStudio, prediction_result
from .inference import registry, Pipeline


class Feedback(BaseModel):
    prediction_id: str
    correct: bool
    error_types: list[str]=Field(default_factory=list)
    corrected_text: str=Field(default='',max_length=1500)

    @model_validator(mode='after')
    def valid(self):
        allowed={'missed','false_positive','recognition','blur','rotation','other'}
        if set(self.error_types)-allowed: raise ValueError('Unknown error type')
        if self.correct and (self.error_types or self.corrected_text): raise ValueError('Correct feedback cannot contain corrections')
        if not self.correct and not self.error_types: raise ValueError('Select at least one error type')
        return self


class Deployment(BaseModel):
    model_version:str=Field(pattern=r'^[a-z0-9-]{1,48}$')


def gate(candidate,current):
    for metrics in [candidate,current] if current else [candidate]:
        if metrics.get('split')!='val' or metrics.get('failed_pages') or metrics.get('coverage',{}).get('missing_pages'):
            raise ValueError('Deployment requires complete validation metrics with no failed/missing pages')
        import math
        if metrics.get("pages")!=30 or metrics.get("gt")!=240 or not all(
            isinstance(metrics.get(k),(int,float)) and math.isfinite(metrics[k]) and 0 <= metrics[k] <= 1 for k in ("map50","ocr_accuracy","f1")):
            raise ValueError("Invalid validation coverage or metrics")
        if not metrics.get('device') or not metrics.get('summary'):
            raise ValueError('Missing device or validation set identity')
        if all(k in metrics for k in ('tp','wrong','miss','extra','pred')):
            tp,wrong,miss,extra,pred=(metrics[k] for k in ('tp','wrong','miss','extra','pred'))
            if any(type(q) is not int or q<0 for q in (tp,wrong,miss,extra,pred)) or tp+wrong+miss!=metrics['gt'] or tp+wrong+extra!=pred:
                raise ValueError('Validation counts do not reconcile')
            if abs(metrics['f1']-2*tp/(metrics['gt']+pred))>1e-8 or abs(metrics['ocr_accuracy']-tp/max(1,tp+wrong))>1e-8:
                raise ValueError('Metrics do not match validation counts')
        if not (0 < metrics["latency_p95_ms"] < float("inf")):
            raise ValueError("Invalid P95")
    if current:
        if candidate.get('device')!=current.get('device') or candidate.get('summary')!=current.get('summary'):
            raise ValueError('Deployment gate requires a matched benchmark environment')
        for metric in ['map50','ocr_accuracy']:
            if candidate[metric]<current[metric]: raise ValueError(f'Validation regression: {metric}')
        if candidate['f1']<current['f1']: raise ValueError('Validation regression: whole-page F1')
        if candidate['latency_p95_ms']>current['latency_p95_ms']*1.2: raise ValueError('P95 latency exceeds 1.2x gate')


def create_app(root=None,pipeline_factory=None,ls_factory=None,mount_gradio=False):
    root=Path(root or EXP/'runtime');store=Store(root)
    app=FastAPI(title='口算作业数据闭环');app.state.store=store
    studio=urlsplit(os.environ.get('LABEL_STUDIO_URL','http://127.0.0.1:8080'))
    origins={f'{studio.scheme}://{studio.netloc}'}
    if studio.hostname in ['127.0.0.1','localhost']:
        port=f':{studio.port}' if studio.port else ''
        origins.update(f'{studio.scheme}://{host}{port}' for host in ['127.0.0.1','localhost'])
    app.add_middleware(CORSMiddleware,allow_origins=sorted(origins),allow_credentials=True,
                       allow_methods=['GET','POST','OPTIONS'],allow_headers=['*'])
    lock=threading.RLock();active={'version':None,'pipeline':None}
    pipeline_factory=pipeline_factory or Pipeline
    ls_factory=ls_factory or LabelStudio

    def load(version):
        return pipeline_factory(version)

    def get_pipeline():
        version=store.active_version()
        if not version: raise HTTPException(503,'No deployed model. Complete R0 or explicitly enable official cold-start backend.')
        if active['version']!=version:
            active.update(version=version,pipeline=load(version))
        return active['pipeline']

    def validation(version):
        return registry(version)["validation"]

    def release_pair(version,current):
        if hasattr(app.state,'metric_pair'):return app.state.metric_pair(version,current)
        return validation(version),validation(current) if current else None

    @app.get('/releases')
    def releases():
        return {"versions": [p.stem for p in sorted((STATE/'models').glob('*.json'))],
                "project":os.environ.get("LABEL_STUDIO_PROJECT","")}

    @app.get('/example')
    def example():
        return FileResponse(STATE/'candidate.jpg')

    @app.post('/queue/export')
    def export_annotations():
        from .assets import snapshot
        with lock:
            return snapshot(ls_factory(),store,root)

    @app.exception_handler(KeyError)
    async def missing(request,exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=404,content={'detail':'Unknown ID'})

    @app.get('/health')
    def health():
        return {'status':'UP','model_version':store.active_version(),'queue':store.stats()}

    @app.get('/',response_class=HTMLResponse)
    def home(): return (EXP/'ui.html').read_text(encoding='utf-8')

    @app.post('/images')
    async def upload(request:Request):
        raw=await request.body()
        if not raw or len(raw)>25*1024*1024: raise HTTPException(413,'Image must be between 1 byte and 25 MiB')
        try:
            with Image.open(io.BytesIO(raw)) as original:
                image=ImageOps.exif_transpose(original).convert('RGB')
        except (UnidentifiedImageError,OSError,Image.DecompressionBombError): raise HTTPException(422,'Unreadable image')
        image_id=hashlib.sha256(raw).hexdigest()
        from .isolation import protected
        if protected(image_id,image):
            raise HTTPException(409,'此页已锁定为验证或测试样本，禁止进入反馈池。')
        original_path=root/'originals'/image_id;original_path.parent.mkdir(parents=True,exist_ok=True)
        if not original_path.exists(): original_path.write_bytes(raw)
        path=root/'images'/f'{image_id}.png';path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists(): image.save(path)
        store.add_image(image_id,path.resolve(),image.width,image.height)
        return {'image_id':image_id,'url':'/images/'+image_id,'width':image.width,'height':image.height}

    @app.get('/images/{image_id}')
    def image(image_id:str): return FileResponse(store.image(image_id)['path'])

    @app.post('/predict')
    async def predict(request:Request):
        payload=await request.json()
        # Label Studio ML backend contract: predictions aligned to the task list.
        if 'tasks' in payload:
            with lock:
                pipeline=get_pipeline();results=[]
                for task in payload['tasks']:
                    image_id=task['data'].get('image_id') or task['data']['external_id'].split(':')[0]
                    record=store.image(image_id)
                    with Image.open(record['path']) as im: regions=pipeline.predict(im)
                    results.append({'result':prediction_result(regions,record['width'],record['height']),
                                    'model_version':pipeline.model_version,'score':min((r['score'] for r in regions),default=0.0)})
                return {'results':results,'model_version':pipeline.model_version}
        if not payload.get('image_id'): raise HTTPException(422,'image_id is required')
        record=store.image(payload['image_id'])
        with lock:
            pipeline=get_pipeline()
            with Image.open(record['path']) as im: regions=pipeline.predict(im)
            return store.prediction(payload['image_id'],pipeline.model_version,regions)

    @app.post('/setup')
    def setup(): return {'model_version':store.active_version() or 'unavailable'}

    @app.post('/webhook')
    def webhook(): return {'status':'received','training':'manual trigger from local review UI'}

    @app.post('/feedback')
    def feedback(payload:Feedback):
        with lock:
            value=store.feedback(payload.prediction_id,payload.model_dump(exclude={'prediction_id'}))
        # Synchronous delivery is intentional for the small demo; a failed LS stays in the retry queue.
        try:
            result=ls_factory().drain(store,os.environ.get('WORKSHEET_PUBLIC_URL','http://127.0.0.1:8090'))
        except Exception as e: result=[{'status':'delivery_unavailable','error':str(e)}]
        with store.connect() as db:
            job=db.execute('SELECT task_id,status FROM queue WHERE image_id=?',(value['image_id'],)).fetchone()
        return {**value,'delivery':result,'queue':store.stats(),'job':dict(job) if job and not payload.correct else None}

    @app.get('/queue/stats')
    def stats(): return store.stats()

    @app.post('/queue/sync')
    def sync():
        try: return {'results':ls_factory().drain(store,os.environ.get('WORKSHEET_PUBLIC_URL','http://127.0.0.1:8090')),'queue':store.stats()}
        except Exception as e: raise HTTPException(503,str(e))

    @app.post('/deploy')
    def deploy(payload:Deployment):
        try:
            with lock:
                current=store.active_version()
                gate(*release_pair(payload.model_version,current))
                candidate=load(payload.model_version)
                if not candidate.health():raise RuntimeError('Candidate health check failed')
                store.activate(payload.model_version)
                active.update(version=payload.model_version,pipeline=candidate)
            return {'model_version':payload.model_version,'status':'active'}
        except (ValueError,OSError,RuntimeError) as e: raise HTTPException(409,str(e))

    @app.post('/rollback')
    def rollback():
        try:
            with lock:
                previous=store.previous_version();candidate=load(previous)
                if not candidate.health():raise RuntimeError('Rollback health check failed')
                store.activate(previous,'rollback');active.update(version=previous,pipeline=candidate)
            return {'model_version':previous,'status':'rolled_back'}
        except (ValueError,OSError,RuntimeError) as e: raise HTTPException(409,str(e))

    @app.post('/annotation/start')
    async def start_annotation(request:Request):
        data=await request.json()
        from .common import digest
        sid=digest({'image':data['image_id'],'condition':data['condition'],'started':time.time_ns()})
        if data['condition'] not in ['manual','prelabel']: raise HTTPException(422,'Invalid condition')
        store.image(data['image_id'])
        with store.connect() as db:
            db.execute('INSERT INTO annotation_sessions(id,image_id,condition,started) VALUES(?,?,?,?)',(sid,data['image_id'],data['condition'],time.time()))
        return {'session_id':sid}

    @app.post('/annotation/finish')
    async def finish_annotation(request:Request):
        data=await request.json()
        with store.connect() as db:
            row=db.execute('SELECT * FROM annotation_sessions WHERE id=?',(data['session_id'],)).fetchone()
            if not row: raise HTTPException(404,'Unknown session')
            if row['elapsed'] is not None: raise HTTPException(409,'Session already finished')
            elapsed=time.time()-row['started']
            db.execute('UPDATE annotation_sessions SET elapsed=?,annotation=? WHERE id=?',(elapsed,json.dumps(data['annotation']),data['session_id']))
        return {'elapsed_seconds':elapsed,'note':'Measured wall time includes idle time; independently review annotation quality.'}

    def auto_publish(version,expected,sequence):
        candidate=load(version)
        if not candidate.health():raise RuntimeError('候选模型健康检查失败')
        with lock:
            with store.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                row=db.execute('SELECT id,model_version FROM deployments ORDER BY id DESC LIMIT 1').fetchone()
                if not row or tuple(row)!=(sequence,expected):
                    raise ValueError('训练期间部署记录已改变，已取消自动切换')
                after,before=release_pair(version,expected)
                gate(after,before)
                if after['f1']<=before['f1']:raise ValueError('F1 未提高')
                from .common import now
                db.execute('INSERT INTO deployments(model_version,created,action) VALUES(?,?,?)',(version,now(),'auto'))
            active.update(version=version,pipeline=candidate)
    app.state.auto_publish=auto_publish
    app.state.deploy_lock=lock
    return app
