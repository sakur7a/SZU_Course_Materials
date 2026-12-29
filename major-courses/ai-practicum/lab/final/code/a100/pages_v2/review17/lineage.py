"""Reconstruct content-addressed labels and joint model versions. Original IDs are unchanged."""
from audit_stats import *
def unique_model(md):
 return dig([md['det']['sha256'],md['ocr']['sha256'],md['det']['threshold']])
def page(q):
 boxes=[dict(box=b['box'],text=b['label'],source_crop=b['id']) for b in q['blocks']]
 return dict(id=q['id'],image_sha256=q['sha256'],labels_sha256=dig(boxes),questions=len(boxes),source='HME100K-public-synthetic')
def main(extra):
 led=[];records={};first=None
 for tag in (['repeat','shift','confirm','new'] if extra else ['repeat','shift','confirm']):
    root=C if tag=='new' else D/tag
    raw=root/'runs' if tag=='new' else root
    plan=read(root/'plan.json');seal=read(root/'sealed.json')
    assert seal['plan']==sha(root/'plan.json')
    dataset=orig if tag=='repeat' else dict(m,cold=orig['cold'])
    ids={p['id']:page(p) for k in ['cold','pool1','pool2','pool3'] for p in dataset[k]}
    val_id=dig([page(p) for p in dataset['val']])
    source=dig({name:sha(D/name) for name in ['repeat.py','bound.py','paddle-bound']}|{'trial':sha(D.parent/'server/code/trial.py')}) if tag=='repeat' else dig(plan['versions'] if tag=='new' else plan['version']['code'])
    for z in plan['seeds']:
     for arm in plan.get('arms',['random','feedback']):
        ref=raw/str(z)/arm;models=read(ref/(arm+'_lock.json'))
        parent='cold'
        if first is None:first=unique_model(models['cold'])
        assert unique_model(models['cold'])==first
        train=[p['id'] for p in orig['cold']]
        previous_dataset=dig([ids[p] for p in train])
        records[previous_dataset]=[ids[p] for p in train]
        machine=ref/(f'{arm}-machine.json' if tag=='repeat' else 'machine.json')
        for n in (1,2,3):
            run=f'r{n}-{arm}';q=models[run];sel=ref/(run+'_selection.json');pick=read(sel)
            assert pick['previous']==parent
            train+=pick['added']
            assert train==pick['training_pages'] and len(train)==len(set(train))
            rec=[ids[t] for t in train]
            assert len({r['image_sha256'] for r in rec})==len(rec)
            dataset_id=dig(rec);records[dataset_id]=rec
            assert q['det']['init_sha256']==models[parent]['det']['sha256']
            assert q['ocr']['initialization_sha256']==models[parent]['ocr']['sha256']
            pred=root/'pred'/str(z)/run
            receipt=read(pred/'receipt.json')
            assert receipt['model']['det_sha256']==q['det']['sha256'] and receipt['model']['ocr_sha256']==q['ocr']['sha256']
            assert receipt.get('lock',receipt.get('seal'))==sha(root/'sealed.json')
            steps=q['ocr']['steps_per_epoch']*q['ocr']['epochs']
            param=dict(training_seed=z+n,det_epochs=q['det']['epochs'],det_batch=8 if tag=='repeat' else 4,det_lr=.001 if tag=='repeat' else .00032,ocr_epochs=q['ocr']['epochs'],ocr_steps=steps,ocr_batch=16,ocr_lr=.00002 if tag=='repeat' else .00003,ocr_yaml=q['ocr']['config_sha256'],initialization=unique_model(models[parent]),validation=val_id)
            led.append(dict(study=tag,seed=z,arm=arm,round=n,public_pages=len(train),self_collected=0,real_user_pages=0,questions=sum(r['questions'] for r in rec),source_code=source,training_config=dig(param),dataset_version=dataset_id,previous_dataset=previous_dataset,image_list=dig([r['image_sha256'] for r in rec]),selection=sha(sel),**param,plan=seal['plan'],environment=sha(machine),threshold=q['det']['threshold'],model=unique_model(q),yolo=q['det']['sha256'],ocr=q['ocr']['sha256'],predictions=sha(pred/'test.json')))
            parent=run;previous_dataset=dataset_id
 assert len(led)==(444 if extra else 300)
 csvout(S/'version_chain.csv',led);write(S/'dataset_index.json',records)
 print('versions',len(led),'data sets incl R0',len(records))
 for r in led:
    if r['arm']=='quota' and r['seed']==610708:print(r['round'],r['image_list'][:8],r['dataset_version'][:8],r['initialization'][:8],r['model'][:8])
if __name__=='__main__':main('--new' in sys.argv)
