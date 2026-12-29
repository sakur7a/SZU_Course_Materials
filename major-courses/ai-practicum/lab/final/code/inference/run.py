"""Install requirements.txt. Run python run.py --check for all four versions.
For the deployed combination use python run.py --image <page.jpg> --version live-462cfb5ebd3b.
For the web UI, set LABEL_STUDIO_PROJECT and LABEL_STUDIO_TOKEN and run python run.py.
LS configuration is read from the local process environment, never from a packaged account."""
from pathlib import Path
import sys,os,threading,json
D=Path(__file__).resolve().parent
os.environ['WORKSHEET_EXPERIMENT_DIR']=str(D)
os.environ['WORKSHEET_PUBLIC_URL']='http://127.0.0.1:18320'
os.environ.setdefault('LABEL_STUDIO_URL','http://127.0.0.1:18191')
from cpu import registry
from detector import Live as Static
from loop.common import read
from PIL import Image, ImageOps
cache={}
class Portable:
    def __init__(self,version):
        self.model_version=version;v=registry(version);self.release=v['id']
        if version not in cache:cache[version]=Static(v)
        self.net=cache[version]
    def predict(self,im):return sorted(self.net.predict(im)[0],key=lambda r:(r['xyxy'][1]//64,r['xyxy'][0]))
    def health(self):
        with Image.open(D/'state/candidate.jpg') as im:return bool(self.predict(im))
def run():
    if '--check' in sys.argv or '--image' in sys.argv:
        file=D/'state/numbers.png' if '--image' not in sys.argv else Path(sys.argv[sys.argv.index('--image')+1])
        versions=['r0','r3-feedback','r3-quota','live-462cfb5ebd3b']
        if '--version' in sys.argv:
            selected=sys.argv[sys.argv.index('--version')+1]
            if selected not in versions:raise SystemExit('Unknown model version')
            versions=[selected]
        for version in versions:
            net=Portable(version)
            with Image.open(file) as im:rows=net.predict(ImageOps.exif_transpose(im).convert('RGB'))
            print(json.dumps(dict(version=version,count=len(rows),regions=rows),ensure_ascii=False),flush=True)
        return
    from loop.service import create_app,gate
    from loop.store import Store
    from fastapi.responses import FileResponse
    import uvicorn
    if not all(os.environ.get(k) for k in ('LABEL_STUDIO_PROJECT','LABEL_STUDIO_TOKEN')):
        raise SystemExit('Set LABEL_STUDIO_PROJECT and LABEL_STUDIO_TOKEN for a dedicated local project. For standalone recognition run python run.py --check')
    store=Store(D/'runtime')
    if not store.active_version():
        gate(registry('r0')['validation'],None)
        if not Portable('r0').health():raise RuntimeError('Cold health check failed')
        store.activate('r0')
        gate(registry('r3-feedback')['validation'],registry('r0')['validation'])
        if not Portable('r3-feedback').health():raise RuntimeError('R3 health check failed')
        store.activate('r3-feedback')
        gate(registry('r3-quota')['validation'],registry('r3-feedback')['validation'])
        if not Portable('r3-quota').health():raise RuntimeError('Quota health check failed')
        store.activate('r3-quota')
    app=create_app(root=D/'runtime',pipeline_factory=Portable)
    # The published model is available for direct inference. The local CPU
    # comparison panel uses only versions evaluated together in that backend.
    for route in app.routes:
        if route.path=='/releases':
            app.routes.remove(route);break
    @app.get('/releases')
    def releases():
        return dict(versions=['r0','r3-feedback','r3-quota'],project=os.environ['LABEL_STUDIO_PROJECT'])
    @app.get('/number-sheet')
    def number():return FileResponse(D/'state/numbers.png')
    @app.get('/desk-id')
    def desk():return dict(kind='szu-sheet-v2')
    uvicorn.run(app,host='127.0.0.1',port=18320,workers=1)
if __name__=='__main__':run()
