"""Classroom demonstration. Local browser, isolated Label Studio project, local WSL worker."""
from pathlib import Path
import sys,os,threading,base64,io,uuid,json,time,socket,webbrowser,subprocess as sp,atexit,traceback,shutil
D=Path(__file__).resolve().parent;V=D.parent;E=V.parents[1]
sys.path[:0]=[str(V/'.api_deps'),str(V/'desk')]
P='http://127.0.0.1:18321';L='http://127.0.0.1:18191'
os.environ.update(WORKSHEET_EXPERIMENT_DIR=str(D),WORKSHEET_PUBLIC_URL=P,LABEL_STUDIO_URL=L)
import requests,uvicorn
from fastapi import HTTPException,Request
from fastapi.responses import FileResponse
from loop.common import write,read,sha,digest,now
from loop.service import create_app,gate
from loop.labelstudio import LabelStudio,LABEL_CONFIG,prediction_result
from loop.assets import snapshot
from loop.store import Store
from PIL import Image
R=D/'sessions';R.mkdir(exist_ok=True)
(D/'state/models').mkdir(parents=True,exist_ok=True)
for file in ['holdout.json','holdout_pixels.json']:
 shutil.copyfile(V/'desk/state'/file,D/'state'/file)
for fn in ('numbers.png','candidate.jpg'):
 src=V/'desk/state'/fn
 shutil.copyfile(src,D/'state'/fn)
http=requests.Session();http.trust_env=False
lock=threading.RLock()
busy=threading.Lock()
class Worker:
 child=None
 ready=False
 gpu='初始化中'
 def receive(self,progress=None):
  while True:
   line=self.child.stdout.readline()
   if not line:raise RuntimeError('本机推理进程已退出，请查看 defense/worker.log')
   if not line.startswith('@@'):continue
   v=json.loads(line[2:])
   if 'error' in v:raise RuntimeError(v['error'])
   if 'step' in v:
    if progress:progress(v)
   else:return v
 def start(self):
  with lock:
   if self.child and self.child.poll() is None and self.ready:return
   self.ready=False
   with (D/'worker.log').open('ab') as f:
    self.child=sp.Popen(['wsl.exe','-d','Ubuntu-22.04','--','bash','/mnt/d/2026_2/ai/lab/end/a100/pages_v2/defense/run.sh','worker.py'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=f,encoding='utf8',errors='replace',creationflags=sp.CREATE_NO_WINDOW)
   res=self.receive();self.gpu=res['gpu'];self.ready=True
 def run(self,q,progress=None):
  with lock:
   self.start();self.child.stdin.write(json.dumps(q)+'\n');self.child.stdin.flush()
   return self.receive(progress)['result']
 def close(self):
  if self.child and self.child.poll() is None:self.child.stdin.close()
worker=Worker();atexit.register(worker.close)
def warm():
 try:worker.start()
 except Exception:worker.gpu='加载失败，点击识别重试';traceback.print_exc()
class Local:
 def __init__(self,v):
  self.model_version=v;self.release=v
  if v!='base':
   assert v.startswith('head-') and sha(D/'heads'/(v+'.npz'))[:20]==v[5:]
 def predict(self,im):
  buf=io.BytesIO();im.convert('RGB').save(buf,'PNG')
  r=worker.run(dict(cmd='predict',version=self.model_version,image=base64.b64encode(buf.getvalue()).decode()))
  return sorted(r['regions'],key=lambda v:(v['xyxy'][1]//64,v['xyxy'][0]))
 def health(self):
  with Image.open(D/'state/numbers.png') as im:return bool(self.predict(im))
def studio():
 path=E/'migration_audit/local_runtime'
 try:http.get(L+'/',timeout=4).raise_for_status()
 except requests.RequestException:sp.run([sys.executable,str(path/'start_label_studio.py')],check=True,stdout=sp.DEVNULL)
 for i in range(120):
  try:
   if http.get(L+'/',timeout=3).status_code<500:break
  except requests.RequestException:pass
  time.sleep(1)
 return read(path/'private/credentials.json')['token']
def set_session(new=False):
 name=uuid.uuid4().hex[:10] if new or not (R/'active.json').exists() else read(R/'active.json')['key']
 root=R/name;root.mkdir(exist_ok=True)
 ls=LabelStudio(url=L,token=token,project=None)
 title='整页作业 · 本机演示 '+name
 if not (root/'ls.json').exists():
  c=ls.request('POST','/api/projects/',json={'title':title,'label_config':LABEL_CONFIG})
  write(root/'ls.json',dict(project=c['id']))
 ls.project=read(root/'ls.json')['project']
 assert ls.request('GET',f'/api/projects/{ls.project}/')['title']==title
 os.environ['LABEL_STUDIO_PROJECT']=str(ls.project)
 client=lambda:LabelStudio(url=L,token=token,project=ls.project)
 app=create_app(root=root,pipeline_factory=Local,ls_factory=client)
 st=app.state.store
 if not st.active_version():st.activate('base')
 status=root/'status.json'
 def update(**kw):write(status,dict(updated=now(),**kw))
 if status.exists() and read(status)['state']=='running':update(state='failed',message='上次运行中断，可以重新提交')
 def result():return read(status) if status.exists() else dict(state='idle')
 @app.get('/demo')
 def info():
  with st.connect() as db:
   rows=[dict(r) for r in db.execute('select image_id,task_id,status from queue order by rowid desc')]
   versions=[dict(r) for r in db.execute('select model_version,action,created from deployments order by id desc limit 8')]
  return dict(key=name,project=ls.project,ready=worker.ready,device=worker.gpu,queue=st.stats(),tasks=rows,active=st.active_version(),versions=versions,job=result(),examples=list(examples))
 @app.post('/fresh')
 def fresh():
  if not busy.acquire(False):raise HTTPException(409,'训练期间无法新建场次')
  try:set_session(True);return {'ok':True}
  finally:busy.release()
 @app.get('/demo/sample/{i}')
 def example(i:int):
  if not 0<=i<len(examples):raise HTTPException(404)
  return FileResponse(V/'sheet/images'/(list(examples)[i]+'.jpg'))
 @app.get('/demo/task/{tid}')
 def confirm_task(tid:int):
  with st.connect() as db:row=db.execute('select * from queue where task_id=?',(tid,)).fetchone()
  if not row:raise HTTPException(404,'本场次没有该任务')
  t=ls.request('GET',f'/api/tasks/{tid}/')
  data=t['data']
  if t['project']!=ls.project or data['image_id']!=row['image_id']:raise HTTPException(409,'平台任务与原图不匹配')
  event=data['feedback_events'][-1]
  snap=event['prediction_snapshot']
  with st.connect() as db:local=db.execute('select payload from predictions where id=? and image_id=?',(event['prediction_id'],row['image_id'])).fetchone()
  if not local or json.loads(local[0])!=snap or sha(root/'originals'/row['image_id'])!=row['image_id']:raise HTTPException(409,'快照校验未通过')
  return dict(task=t['id'],project=ls.project,image=row['image_id'],prediction=event['prediction_id'],boxes=len(snap['regions']),correction=event['feedback'].get('corrected_text',''),status='已审校' if t['is_labeled'] else '待标注',verified=True)
 write(R/'active.json',dict(key=name))
 global active
 active=app
async def route(scope,receive,send):
 if scope['type']=='http':
  head=dict(scope['headers'])
  if scope['method']=='POST' and scope['path'] not in ('/images','/predict','/feedback','/queue/sync','/fresh','/setup','/webhook'):
   from fastapi.responses import PlainTextResponse
   return await PlainTextResponse('课堂演示只开放识别与反馈。',405)
  if head.get(b'host') not in (b'127.0.0.1:18321',b'localhost:18321') or (scope['method']=='POST' and head.get(b'origin') not in (None,P.encode(),b'http://localhost:18321',L.encode())):
   from fastapi.responses import PlainTextResponse
   return await PlainTextResponse('local only',403)(scope,receive,send)
 await active(scope,receive,send)
if __name__=='__main__':
 try:
  if http.get(P+'/demo',timeout=4).status_code==200:
   if '--open' in sys.argv:webbrowser.open(P)
   sys.exit()
 except requests.RequestException:pass
 names=read(D/'sample_ids.json')
 examples={i:next(p for k,rows in read(V/'manifest.json').items() if k.startswith('pool') for p in rows if p['id']==i) for i in names}
 threading.Thread(target=warm,daemon=True).start()
 token=studio();set_session()
 if '--open' in sys.argv:threading.Timer(1.4,lambda:webbrowser.open(P)).start()
 uvicorn.run(route,host='127.0.0.1',port=18321,log_level='warning',lifespan='off',interface='asgi3')
