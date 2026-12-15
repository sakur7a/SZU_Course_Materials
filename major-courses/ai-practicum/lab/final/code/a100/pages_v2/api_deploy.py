"""Isolated real-weight API check for the independently exported Label Studio training chain."""
import os,sys,shutil,tempfile,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent;W=D.parent;A=D/'bridge';E=A/'sandbox'
sys.path[:0]=[str(W/'service/deps'),str(W/'service')]
os.environ.update(WORKSHEET_EXPERIMENT_DIR=str(E),WORKSHEET_DEVICE='gpu',NO_ALBUMENTATIONS_UPDATE='1')
from loop.common import read,write,sha,digest
from loop.service import create_app,gate
from fastapi.testclient import TestClient
def artifact(p,h):
    assert sha(p)==h
    return dict(path=Path(os.path.relpath(p,E)).as_posix(),sha256=h)
def prepare():
    scores=read(A/'validations.json')
    lock=read(A/'lock.json')
    assert sha(A/'lock.json')==scores['lock']
    pools=read(D/'sheet/train.json')
    hidden=read(D/'sheet/test_ids.json')
    state=E/'state';state.mkdir(parents=True,exist_ok=True)
    write(state/'holdout.json',[v['sha256'] for v in pools['val']+hidden],immutable=True)
    selected={p['id'] for p in read(A/'r3-feedback/training.json')}
    sample=next(p for p in pools['pool1'] if p['id'] not in selected)
    f=D/'sheet/images'/(sample['id']+'.jpg')
    assert sha(f)==sample['sha256']
    shutil.copyfile(f,state/'candidate.jpg')
    for name,m in lock['models'].items():
        item=scores['scores'][name]
        known=read(A/name/'val.json')
        assert [p['id'] for p in known]==scores['validation_ids']==[q['id'] for q in pools['val']]
        assert m['det']['threshold']==item['threshold']
        meta=dict(version=name,training_model=digest(m),threshold=item['threshold'],
            detector=artifact(Path(m['det']['path']),item['det_sha256']),
            recognizer=artifact(Path(m['ocr']['checkpoint']),item['ocr_sha256']),
            config=artifact(Path(m['ocr']['config']),item['config_sha256']),
            dictionary=artifact(W/'vendor/ppocr/utils/dict/ppocrv5_dict.txt','d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'),
            validation={**item['val'],'split':'val','failed_pages':0,'coverage':{'missing_pages':[]},
            'device':'A100','summary':sha(A/'validations.json'),'source':sha(A/name/'val.json')})
        meta['id']=digest(meta)
        write(state/'models'/(name+'.json'),meta)
    return sample
def main():
    sample=prepare();state=E/'state'
    root=Path(tempfile.mkdtemp(dir=E,prefix='validation-'))
    log=[];checks=[]
    with TestClient(create_app(root=root)) as c:
        def activate(ver):
            active=c.get('/health').json()['model_version']
            expected=200
            if ver:
                candidate=read(state/'models'/(ver+'.json'))['validation']
                try:gate(candidate,read(state/'models'/(active+'.json'))['validation'] if active else None)
                except ValueError:expected=409
                r=c.post('/deploy',json={'model_version':ver})
            else:r=c.post('/rollback')
            current=c.get('/health').json()['model_version']
            log.append(dict(operation=ver or 'rollback',old=active,code=r.status_code,expected=expected,active=current,body=r.json()))
            print(log[-1],flush=True)
            assert expected==r.status_code and current==(active if expected==409 else ver or 'cold')
            return current
        activate('cold')
        raw=c.get('/example').content
        key=c.post('/images',content=raw).json()['image_id']
        assert key==sample['sha256']
        for name in ('r3-feedback','r2-feedback','r1-feedback'):
            current=activate(name)
            if current!='cold':
                p=c.post('/predict',json={'image_id':key}).json()
                assert p['model_version']==current and p['regions']
                checks.append(p)
                activate(None)
        if checks:
            active=activate(checks[0]['model_version'])
            p=c.post('/predict',json={'image_id':key}).json()
            assert active==p['model_version']
    write(A/'api.json',dict(script=sha(Path(__file__)),kind='FastAPI TestClient, isolated, no live switching',operations=log,sample=sample['id'],pred=checks,
                           validation=sha(A/'validations.json'),device=os.environ.get('WORKSHEET_GPU')))
    print('SMOKE COMPLETE',flush=True)
if __name__=='__main__':main()
