"""Isolated server-side FastAPI deployment on one available A100. No login state or private uploads."""
from pathlib import Path
import os,sys,json,shutil,logging,tempfile
D=Path(__file__).resolve().parent
W=D.parent
sys.path.insert(0,str(D/'deps'))
os.environ.update(WORKSHEET_EXPERIMENT_DIR=str(D),WORKSHEET_DEVICE="gpu",NO_ALBUMENTATIONS_UPDATE="1")
from loop.common import sha,read,digest,write
from loop.service import create_app
from fastapi.testclient import TestClient
out=W/'results/a100-v1'
base=W/'base'
def artifact(p,d):
    assert sha(p)==d
    return dict(path=Path(os.path.relpath(p,D)).as_posix(),sha256=d)
def setup():
    manifest=read(out/'public_page_manifest.json')
    stats=read(out/'summary.json')
    assert sha(out/'summary.json')==read(out/'progress.json')['summary_sha256']
    lock=read(out/'feedback_lock.json')
    assert sha(out/'public_page_manifest.json')==lock['cohorts_sha256']
    write(D/'state/holdout.json',[p['sha256'] for k in ('val','test') for p in manifest[k]],immutable=True)
    sample=W/'data/pages/images/pool1-000.jpg'
    assert sha(sample)==manifest['pool1'][0]['sha256']
    shutil.copyfile(sample,D/'state/candidate.jpg')
    for v in ('cold','r3-random','r3-feedback','r3-feedback-lite'):
        item=stats[v]
        src=base if v=='cold' else out
        k=v.removesuffix('-lite')
        ref=lock["models"][k]
        ck=src/'runs'/k/'final.pdparams' if v==k else out/'recognizer.npz'
        assert item['threshold']==ref['det']['threshold']
        pages=read(out/v/'val.json')
        assert [p['id'] for p in pages]==[p['id'] for p in manifest['val']]
        meta=dict(version=v,training_model=digest(ref),detector=artifact(src/'page_models'/k/'detector.pt',item['det_sha256']),
            recognizer=artifact(ck,item['ocr_sha256']),threshold=item['threshold'],
            config=artifact(src/'runs'/k/'training.yml',item['config_sha256']),
            dictionary=artifact(W/'vendor/ppocr/utils/dict/ppocrv5_dict.txt','d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'),
            validation={**item['val'],"split":"val","failed_pages":0,"coverage":{"missing_pages":[]},
                "device":"A100","summary":sha(out/'summary.json'),"source":sha(out/v/'val.json')})
        meta['id']=digest(meta)
        write(D/'state/models'/(v+'.json'),meta,immutable=True)
def test():
    setup()
    records=[]
    root=Path(tempfile.mkdtemp(dir=D,prefix='accept-'))
    with TestClient(create_app(root=root)) as client:
        def change(version,code=200):
            r=client.post("/deploy",json={"model_version":version}) if version else client.post("/rollback")
            print(version,r.status_code,r.text[:120],flush=True)
            assert r.status_code==code
            current=client.get('/health').json()['model_version']
            records.append({"requested":version or 'rollback',"active":current,"response":r.json(),"code":code})
            return current
        assert change("cold")=="cold"
        assert change("r3-feedback")=="r3-feedback"
        assert change("r3-feedback-lite",409)=="r3-feedback"
        raw=client.get('/example').content
        key=client.post('/images',content=raw).json()['image_id']
        pred=client.post('/predict',json={'image_id':key}).json()
        assert pred['model_version']=='r3-feedback' and pred['regions']
        assert change(None)=="cold"
        assert change('r3-random')=="r3-random"
        assert change(None)=="cold"
        assert change('r3-feedback')=="r3-feedback"
        write(D/'api_check.json',dict(kind='FastAPI TestClient, real A100, no network listener',gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
             operations=records,prediction=pred))
        print('ok',len(pred['regions']))
if __name__=='__main__':
    if '--serve' in sys.argv:
        import uvicorn
        setup()
        uvicorn.run(create_app(),host='127.0.0.1',port=18290,workers=1)
    else:test()

