"""Launch a local-only whole-page review service. Browser and API live on Windows, CPU inference is held in WSL."""
import sys,os,atexit,io,subprocess,socket,time,json,threading,base64,webbrowser
from pathlib import Path
D=Path(__file__).resolve().parent;R=D/'runtime';R.mkdir(exist_ok=True);E=D.parents[2]
sys.path.insert(0,str(D.parent/'.api_deps'))
os.environ.update(WORKSHEET_EXPERIMENT_DIR=str(D),WORKSHEET_PUBLIC_URL='http://127.0.0.1:18320')
import requests,uvicorn
from loop.common import read,write
from loop.inference import registry
from loop.labelstudio import LabelStudio,LABEL_CONFIG
from loop.service import create_app
from loop.store import Store
from fastapi.responses import FileResponse
from fastapi import HTTPException
P='http://127.0.0.1:18320'
T='http://127.0.0.1:18191'
L=E/'migration_audit/local_runtime'
def probe(port):
    with socket.socket() as s:
        s.settimeout(.6)
        return s.connect_ex(('127.0.0.1',port))==0
def studio():
    if not probe(18191):
        subprocess.run([sys.executable,'-X','utf8',str(L/'start_label_studio.py')],check=True,stdout=subprocess.DEVNULL)
    session=requests.Session();session.trust_env=False
    for i in range(90):
        try:
            if session.get(T+'/',timeout=2).status_code<500:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('无法连接本机标注平台')
    info=R/'project.json';name='整页作业 · 课堂反馈队列 V2'
    tok=read(L/'private/credentials.json')['token']
    ls=LabelStudio(url=T,token=tok,project=read(info)['project'] if info.exists() else None)
    ls.request('GET','/api/projects/')
    if not ls.project:
        ls.project=ls.request('POST','/api/projects/',json={'title':name,'label_config':LABEL_CONFIG})['id']
        write(info,dict(project=ls.project),immutable=True)
    assert ls.request('GET',f'/api/projects/{ls.project}/')['title']==name
    os.environ['LABEL_STUDIO_PROJECT']=str(ls.project)
    return lambda:LabelStudio(url=T,token=tok,project=ls.project)
def linux(p):return '/mnt/'+p.drive[0].lower()+'/'+p.as_posix()[3:]
class Worker:
    def __init__(self):
        self.lock=threading.RLock();self.child=None
    def read(self):
        while True:
            r=self.child.stdout.readline()
            if not r:raise RuntimeError('本地推理进程已退出，请检查 runtime/worker.log')
            if r.startswith('@'):return json.loads(r[1:])
    def start(self):
        with self.lock:
            if not self.child or self.child.poll() is not None:
                with (R/'worker.log').open('ab') as log:
                    self.child=subprocess.Popen(['wsl.exe','-d','Ubuntu-22.04','--',linux(E/'runtime_env/bin/python'),'-u',linux(D/'cpu.py'),'worker'],
                      creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,encoding='utf8',errors='replace')
                assert self.read()=='ready'
    def run(self,version,im=None):
        with self.lock:
            self.start();q={'version':version}
            if im is not None:
                sink=io.BytesIO();im.save(sink,format='PNG');q['data']=base64.b64encode(sink.getvalue()).decode('ascii')
            self.child.stdin.write(json.dumps(q)+'\n');self.child.stdin.flush();reply=self.read()
            if reply.get('error'):raise RuntimeError(reply['error'])
            return reply['regions']
    def close(self):
        if self.child and self.child.poll() is None:self.child.stdin.close()
worker=Worker();atexit.register(worker.close)
class Cpu:
    def __init__(self,v):
        meta=registry(v)
        self.model_version=v;self.release=meta['id']
    def predict(self,im):return worker.run(self.model_version,im)
    def health(self):
        if not worker.run(self.model_version):raise RuntimeError('健康检查未识别到示例')
        return True
def run():
    open_ui='--open' in sys.argv
    if probe(18320):
        s=requests.Session();s.trust_env=False
        assert s.get(P+'/desk-id',timeout=10).json().get('kind')=='szu-sheet-v2'
        if open_ui:webbrowser.open(P)
        return
    ls_factory=studio();app=create_app(root=R,pipeline_factory=Cpu,ls_factory=ls_factory)
    @app.get('/desk-id')
    def status():return {'kind':'szu-sheet-v2'}
    @app.get('/number-sheet')
    def numbers():return FileResponse(D/'state/numbers.jpg')
    init=Store(R)
    if not init.active_version():
        from loop.service import gate
        gate(registry('r0')['validation'],None)
        Cpu('r0').health();init.activate('r0')
    else:Cpu(init.active_version()).health()
    if open_ui:threading.Timer(1.2,lambda:webbrowser.open(P)).start()
    uvicorn.run(app,host='127.0.0.1',port=18320,workers=1,log_level='warning')
if __name__=='__main__':run()
