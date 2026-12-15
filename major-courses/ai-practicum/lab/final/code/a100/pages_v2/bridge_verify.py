"""Trace local simulated corrections to the independent deployment experiment, excluding private records."""
from scorelib import *
def verify_replay():
    data=read(D/'manifest.json')
    previous=[];ids=[];count=0
    for i in (1,2,3):
        k=f'r{i}-feedback';root=D/'ls_replay'/k;receipt=read(root/'receipt.json')
        path=D/'replay_input'/(k+'_selection.json');sel=read(path)
        src={p['id']:p for p in data['pool'+str(i)]}
        assert receipt['selection']==sha(path) and receipt['handoff']==sha(root/'training.json')
        assert receipt['blocked_validation_upload']==409 and receipt['pages']==i*6 and receipt['boxes']==receipt['crops']==48*i
        assert receipt['queue']['completed']==receipt['pages']
        pool=D/'replay_input'/(k+'_pool.json');assert sel['pool']==sha(pool);pred={r['id']:r for r in read(pool)}
        assert [r['id'] for r in receipt['new_events']]==sel['added']
        for r in receipt['new_events']:
            v=src[r['id']];z=pred[r['id']]
            assert r['sha256']==v['sha256'] and tally(v,z)[0]==r['stats']
            snapshot=read(root/(r['id']+'.json'))
            assert snapshot['prediction_id']==r['prediction_id'] and digest_regions(snapshot['regions'])==r['proposal_hash']
            assert snapshot['model_version']==receipt['model']
            for a,b in zip(snapshot['regions'],z['predictions'],strict=True):
                assert a['xyxy']==b['box'] and a['text']==b['prediction'] and a['score']==b['score']
            ids.append(r['task']);count+=1
        handoff=read(root/'training.json')
        assert handoff[:len(previous)]==previous
        for p in handoff[len(previous):]:
            expect=src[p['id']]
            assert p['sha256']==expect['sha256'] and p['blocks']==[dict(box=b['box'],label=b['label']) for b in expect['blocks']]
        previous=handoff
        if (D/'shift/52009/feedback'/path.name).is_file():
            assert sha(D/'shift/52009/feedback'/path.name)==sha(path)
    assert len(set(ids))==count==18
    print('Verified: 18 selected sheets, 144 boxes, 144 labels, three versioned API exports')
def digest_regions(r):return dig(r)
def api_branch():
    a=D/'bridge'
    results=read(a/'validations.json');lock=read(a/'lock.json')
    assert results['lock']==sha(a/'lock.json') and lock['code']==sha(D/'bridge.py') and lock['driver']==sha(D/'shift.py')
    dev=read(D/'manifest.json')['val']
    assert [t['id'] for t in dev]==results['validation_ids']
    before=None;values=[]
    for i,name in enumerate(('cold','r1-feedback','r2-feedback','r3-feedback')):
        v=results['scores'][name];m=lock['models'][name]
        assert m['det']['sha256']==v['det_sha256'] and m['ocr']['sha256']==v['ocr_sha256']
        if before:
            src=D/'ls_replay'/name
            rec=read(a/(name+'_trained.json'));assert rec['dataset']==read(src/'receipt.json')['dataset'] and rec['snapshot']==sha(src/'training.json')
            assert rec['model']==m and rec['labels']==240+48*i
            assert before['det']['sha256']==m['det']['init_sha256'] and before['ocr']['sha256']==m['ocr']['initialization_sha256']
        stats=metrics(dev,read(a/name/'val.json'),v['threshold'])[0]
        for k,l in [('map50','map50'),('ocr','ocr_accuracy'),('f1','f1'),('p95','latency_p95_ms')]:assert abs(stats[k]-v['val'][l])<1e-8
        before=m;values.append(dict(version=name,pages=30+i*6,annotations=240+i*48,**{k:stats[k] for k in ('map50','ocr','f1','p95','tp','wrong','miss','extra')}))
    smoke=read(a/'api.json')
    assert smoke['script']==sha(D/'api_deploy.py') and smoke['validation']==sha(a/'validations.json')
    for item in smoke['operations']:
        assert item['code']==item['expected'] and (item['code']!=409 or item['old']==item['active'])
    csvout(a/'api_validation.csv',values)
    print('Checked API validation F1:',[round(v['f1']*100,2) for v in values])
    print([(item['operation'],item['code']) for item in smoke['operations']])
if __name__=='__main__':
    verify_replay()
    if (D/'bridge/api.json').exists():api_branch()
