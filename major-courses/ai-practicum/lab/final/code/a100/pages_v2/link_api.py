"""Local, independent public-data replay. No modification of any prior annotation project.
The image and prediction are real; correction and feedback are explicitly simulated.
"""
from pathlib import Path
import os,sys,hashlib,subprocess,json
D=Path(__file__).resolve().parent;E=D.parents[1]
R=D/'ls_replay';state=R/'state';run=R/'runtime'
sys.path.insert(0,str(D/'.api_deps'));sys.path.insert(0,str(E/'kaggle_loop'))
os.environ['WORKSHEET_EXPERIMENT_DIR']=str(R)
from fastapi.testclient import TestClient
from loop.common import read,write,digest,sha
from loop.service import create_app
from loop.labelstudio import LabelStudio,prediction_result,LABEL_CONFIG
from loop.store import Store
from scorelib import tally
ID='固定名单回放 · 整页作业 52009（公开参考模拟）'
def connect():
    acc=read(E/'migration_audit/local_runtime/private/credentials.json')
    data=R/'project.json'
    client=LabelStudio(url='http://127.0.0.1:18191',token=acc['token'],project=read(data)['project'] if data.is_file() else None)
    client.request('GET','/api/projects/')
    if not client.project:
        created=client.request('POST','/api/projects/',json={'title':ID,'label_config':LABEL_CONFIG})
        client.project=int(created['id']);write(data,dict(project=client.project),immutable=True)
    assert client.request('GET',f'/api/projects/{client.project}/')['title']==ID
    return client
def main(n):
    assert n in (1,2,3)
    src=D/'replay_input'
    old=read(D/'manifest.json')
    blocked=[p['sha256'] for tag in ('test','val') for p in old[tag]]
    write(state/'holdout.json',blocked,immutable=True)
    client=connect();store=Store(run)
    name=f'r{n}-feedback';folder=R/name
    before=store.stats()
    sel=read(src/(name+'_selection.json'));assert sel['pool']==sha(src/(name+'_pool.json'))
    pred={r['id']:r for r in read(src/(name+'_pool.json'))}
    allowed={p['id']:p for p in old[f'pool{n}']}
    model='sheet-'+sel['parent'][0][:10]+'-'+sel['parent'][1][:10]
    pending=[];added=[];complete=folder/'receipt.json'
    if complete.exists():
        print('Already verified',read(complete)['dataset']);return
    with TestClient(create_app(root=run,ls_factory=lambda:client)) as test:
        check=test.post('/images',content=(D/'sheet/images/v2-val-000.jpg').read_bytes())
        assert check.status_code==409
        for page_id in sel['added']:
            page=allowed[page_id];key=page['sha256'];image=D/'sheet/images'/(page_id+'.jpg')
            assert sha(image)==key and key not in blocked
            q=pred[page_id];stats,_=tally(page,q)
            err=[s for s,c in [('missed','miss'),('false_positive','extra'),('recognition','wrong')] if stats[c]]
            assert err
            oldpath=folder/(page_id+'.json')
            image_info=test.post('/images',content=image.read_bytes()).json()
            assert image_info['image_id']==key and sha(run/'originals'/key)==key
            regions=[dict(xyxy=v['box'],text=v['prediction'],score=v['score'],ocr_score=v['confidence']) for v in q['predictions']]
            if oldpath.exists():frozen=read(oldpath)
            else:
                frozen=store.prediction(key,model,regions)
                write(oldpath,frozen,immutable=True)
            assert frozen['regions']==regions and frozen['model_version']==model
            request=dict(prediction_id=frozen['prediction_id'],correct=False,error_types=err,corrected_text='[公开参考模拟] 按区域核对手写内容')
            a=test.post('/feedback',json=request);a.raise_for_status();value=a.json()
            if not value.get('job',{}).get('task_id'):
                raise RuntimeError(str(value['job'])[:220])
            b=test.post('/feedback',json=request);b.raise_for_status();again=b.json()
            assert again['feedback_id']==value['feedback_id'] and again['queue']==value['queue'] and again['job']==value['job']
            tid=value['job']['task_id'];t=client.request('GET',f'/api/tasks/{tid}/')
            assert t['project']==client.project and t['data']['image_id']==key
            assert t['data']['prediction_id']==frozen['prediction_id'] and len(t['data']['feedback_events'])==1
            assert t['data']['feedback_events'][0]['prediction_snapshot']['regions']==regions
            assert t['predictions'][0]['model_version']==model and len(t['predictions'][0]['result'])==2*len(regions)
            pending.append((tid,key,page_id));added.append(dict(id=page_id,sha256=key,task=tid,flags=err,stats=stats,proposal_hash=digest(regions),prediction_id=frozen['prediction_id'],feedback_id=value['feedback_id']))
            print('delivered',page_id,tid,len(regions),flush=True)
        assert len(pending)==6
        in_queue=store.stats()
        for tid,key,page_id in pending:
            t=client.request('GET',f'/api/tasks/{tid}/')
            assert t['project']==client.project and t['data']['image_id']==key
            if not t.get('annotations'):
                client.request('PATCH',f'/api/tasks/{tid}/',json={'data':dict(t['data'],source='simulated_public_review',run='52009',round=n,page_id=page_id)})
                truth=prediction_result([dict(xyxy=v['box'],text=v['label']) for v in allowed[page_id]['blocks']],768,768)
                client.request('POST',f'/api/tasks/{tid}/annotations/',json={'result':truth,'was_cancelled':False})
            else:assert t['data'].get('source')=='simulated_public_review'
        result=test.post('/queue/export',json={})
        if result.status_code!=200:raise ValueError(str(result.json())[:190])
        rec=result.json();datasets=run/'exports'/rec['dataset']
        assert rec['pages']==n*6 and rec['boxes']==rec['crops']==n*48
        assert rec['queue']['completed']==6*n and not rec['queue']['awaiting_annotation']
    export=read(datasets/'annotations.json')
    all_m={r['sha256']:r for i in range(1,n+1) for r in old[f'pool{i}']}
    indexed={r['external_id']:r for r in export['annotations']}
    summary=[];snapshot=[]
    for key,r in indexed.items():
        assert r['source']=='simulated_public_review'
        ref=all_m[key];p=ref['id']
        boxes=[dict(box=[round(x) for x in region['xyxy']],label=region['text']) for region in r['boxes']]
        assert boxes==[dict(box=q['box'],label=q['label']) for q in ref['blocks']]
        labels=datasets/'yolo/labels'/(key+'.txt')
        dest=(D/'sheet/labels'/(p+'.txt'))
        a=list(map(float,labels.read_text().split()));b=list(map(float,dest.read_text().split()))
        delta=max(abs(x-y) for x,y in zip(a,b,strict=True))
        assert len(a)==40 and delta<=1.01e-8
        if delta>0:summary.append(dict(page=p,max_delta=delta))
        snapshot.append(dict(id=p,sha256=key,task=r['task_id'],annotation=r['annotation_id'],blocks=boxes))
    snapshot.sort(key=lambda v:sel['training_pages'].index(v['id']))
    assert [v['id'] for v in snapshot]==sel['training_pages'][30:]
    handoff=folder/'training.json'
    write(handoff,snapshot,immutable=True)
    write(complete,dict(kind='post-selection public replay, not manual feedback',project=client.project,stage=n,model=model,selection=sha(src/(name+'_selection.json')),before=before,in_queue=in_queue,
               label_rounding=summary,blocked_validation_upload=check.status_code,duplicate='one job and one event after two identical calls per page',new_events=added,**rec,handoff=sha(handoff)),immutable=True)
    print('complete',rec)
if __name__=='__main__':main(int(sys.argv[1]))
