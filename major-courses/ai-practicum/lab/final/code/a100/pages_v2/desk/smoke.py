"""Loopback-only HTTP acceptance with an isolated Label Studio project. Uses public candidates."""
from pathlib import Path
import sys,requests,time,json
D=Path(__file__).resolve().parent;V=D.parent;E=V.parents[1];base='http://127.0.0.1:18320'
sys.path[:0]=[str(V/'.api_deps'),str(V)]
from loop.labelstudio import LabelStudio
from loop.common import read,write,sha
from scorelib import align,norm
s=requests.Session();s.trust_env=False
def get(uri):
    r=s.get(base+'/'+uri,timeout=30);r.raise_for_status();return r.json()
def post(uri,data,code=200):
    kw={'data':data} if isinstance(data,bytes) else {'json':data}
    r=s.post(base+'/'+uri,**kw,timeout=240)
    if r.status_code!=code:raise RuntimeError((r.status_code,r.text[:150]))
    return r.json()
def main(action):
    assert get('desk-id')['kind']=='szu-sheet-v2'
    release=get('releases');history=[]
    store=V/'proof';store.mkdir(exist_ok=True)
    assert int(release['project'])==read(D/'runtime/project.json')['project']
    step=action!='r0'
    def change(m,code=200):
        rec=post('deploy',{'model_version':m},code) if m else post('rollback',{})
        history.append([m or 'rollback',code,rec,get('health')['model_version']]);print(history[-1])
    if step:
        from loop.service import gate
        candidate=read(D/'state/models/r3-feedback.json')['validation']
        cold=read(D/'state/models/r0.json')['validation']
        if get('health')['model_version']!='r0':raise ValueError('expected R0 before test')
        try:gate(candidate,cold)
        except ValueError:
            change('r3-feedback',409)
            write(store/'gate-rejection.json',history)
            return
        change('r3-feedback')
        assert get('health')['model_version']=='r3-feedback'
        change(None);assert get('health')['model_version']=='r0'
        change('r3-feedback')
    version='r3-feedback' if step else 'r0'
    assert get('health')['model_version']==version
    manifest=read(V/'manifest.json')
    post('images',(V/'sheet/images/v2-val-000.jpg').read_bytes(),409)
    candidates=manifest['pool1']
    if step:
        used=read(D/'assets/r3-feedback/export.json')['selected']
        candidates=[p for p in candidates if p['id'] not in used and p['id']!='v2-pool1-005']
    else:candidates=candidates[5:6]
    for sample in candidates:
        image=V/'sheet/images'/(sample['id']+'.jpg')
        key=post('images',image.read_bytes())['image_id']
        assert key==sha(image)==sample['sha256']
        t=post('predict',{'image_id':key})
        assert t['model_version']==version
        rows=[dict(score=p['score'],box=p['xyxy'],prediction=p['text'],conf=p['ocr_score'],index=i) for i,p in enumerate(t['regions'])]
        errors=[(p,j) for p,j in align(sample['blocks'],rows) if j is not None and norm(p['prediction'])!=sample['blocks'][j]['label']]
        if errors:break
    assert errors
    r,i=max(errors,key=lambda x:x[0]['conf'])
    truth=sample['blocks'][i]['label']
    before=get('queue/stats')
    report=dict(prediction_id=t['prediction_id'],correct=False,error_types=['recognition'],corrected_text=f"框 {r['index']+1} · {r['prediction']} → {truth} [公开参考模拟]")
    a=post('feedback',report);b=post('feedback',report)
    assert a['feedback_id']==b['feedback_id'] and a['job']==b['job'] and a['queue']==b['queue']
    assert b['job']['status']=='awaiting_annotation' and a['queue']['awaiting_annotation']==before['awaiting_annotation']+1
    pid=int(release['project']);tid=b['job']['task_id']
    account=read(E/'migration_audit/local_runtime/private/credentials.json')
    client=LabelStudio(url='http://127.0.0.1:18191',project=pid,token=account['token'])
    remote=client.request('GET',f'/api/tasks/{tid}/')
    assert remote['project']==pid and remote['data']['feedback_events'][0]['prediction_snapshot']['regions']==t['regions']
    assert sha(D/'runtime/originals'/key)==key
    response=post('predict',{'tasks':[{'data':{'image_id':key}}]})
    assert response['model_version']==version and len(response['results'][0]['result'])==2*len(rows)
    out=dict(kind='local HTTP, real CPU inference, simulated public feedback, verified Label Studio task',version=version,
             sample=sample['id'],image_sha256=key,prediction=t,correction=report,queue_before=before,queue_after=b['queue'],
             project=pid,task=tid,duplicate='idempotent',holdout_status=409,deployments=history)
    write(store/f'{version}_http.json',out,immutable=True)
    print('verified',version,sample['id'],r['prediction'],truth,pid,tid,b['queue'])
if __name__=='__main__':main(sys.argv[1])
