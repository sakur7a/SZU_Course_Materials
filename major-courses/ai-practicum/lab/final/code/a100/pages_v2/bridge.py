"""Training integration using only ordered, API-exported annotations (one replay, not another statistical trial)."""
from shift import *
import torch
from PIL import Image
A=D/'bridge'
def measure(tag,m,source,validation):
    txt=inspect.getsource(t.measure)
    token='for split in ("val","test"):'
    assert txt.count(token)==1;txt=txt.replace(token,'for split in ("val",):')
    ns=dict(vars(t));exec(compile(txt,'val_only','exec'),ns)
    return ns['measure'](tag,m,source,dict(val=validation))
def main():
    torch.cuda.set_per_process_memory_fraction(.10,0)
    t.OUT=A;t.MODE='api';t.TEMP=A/'work';t.TEMP.mkdir(exist_ok=True,parents=True);t.hardware()
    old=get(t.INITIAL/'public_page_manifest.json')['cold']
    base=t.init_model()
    v=get(D/'sheet/train.json')['val']
    for p in old+v:
        src=W/'data/pages' if p in old else D/'sheet'
        for folder,suf in [('images','.jpg'),('labels','.txt')]:
            f=A/'inputs'/folder/(p['id']+suf);f.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src/folder/f.name,f)
            if folder=='images':
                assert sha(f)==p['sha256'];p['path']=str(f)
    assert len(v)==30 and len(old)==30
    val=t.boxed_rows(v,'validation')
    prev=base;models={'cold':base};sequence=[]
    for n in [1,2,3]:
        label=f'r{n}-feedback';receipt=get(A/label/'receipt.json');snapshot=A/label/'training.json'
        assert sha(snapshot)==receipt['handoff'] and receipt['pages']==6*n and receipt['crops']==48*n
        new=get(snapshot);assert len(new)==n*6
        assert [p['id'] for p in new[:len(sequence)]]==sequence
        sequence=[p['id'] for p in new]
        assert len(sequence)==len(set(sequence))
        sampled=D/'shift/52009/feedback'/(label+'_selection.json')
        assert sha(sampled)==receipt['selection'] and get(sampled)['training_pages'][30:]==sequence
        for p in new:
            original=D/'sheet/images'/(p['id']+'.jpg');assert sha(original)==p['sha256']
            assert p['id'].startswith('v2-pool') and all(p['sha256']!=r['sha256'] for r in v)
            dest=A/'inputs/images'/original.name
            shutil.copyfile(original,dest)
            p['path']=str(dest)
            assert len(p['blocks'])==8
            txt=A/'inputs/labels'/(p['id']+'.txt')
            txt.write_text(''.join(f'0 {(a+c)/1536:.8f} {(b+d)/1536:.8f} {(c-a)/768:.8f} {(d-b)/768:.8f}\n' for a,b,c,d in [o['box'] for o in p['blocks']]))
            assert sha(txt)==sha(D/'sheet/labels'/txt.name)
        dataset=old+new;seed=59033+n
        rec=A/(label+'_trained.json')
        if not rec.exists():
            tmp=t.TEMP
            with tempfile.TemporaryDirectory(dir=tmp) as scratch:
                t.TEMP=Path(scratch)
                try:
                    yolo,_=yolo_recipe()
                    det=t.calibrate(label,yolo(label,dataset,v,Path(prev['det']['path']),16,seed),v)
                    tr=t.boxed_rows(dataset,'train')
                    ocr=t.train(label,tr,val,Path(prev['ocr']['checkpoint']),6,.00003,seed)
                finally:t.TEMP=tmp
            write(rec,dict(snapshot=sha(snapshot),dataset=receipt['dataset'],pages=30+n*6,labels=len(tr),seed=seed,model=dict(det=det,ocr=ocr)))
        r=get(rec);m=r['model']
        assert r['snapshot']==sha(snapshot) and r['labels']==240+48*n
        assert sha(m['det']['path'])==m['det']['sha256'] and sha(m['ocr']['checkpoint'])==m['ocr']['sha256']
        assert m['det']['init_sha256']==prev['det']['sha256'] and m['ocr']['initialization_sha256']==prev['ocr']['sha256']
        models[label]=prev=m;print('api trained',n,len(sequence),flush=True)
    write(A/'lock.json',dict(code=sha(D/'bridge.py'),driver=sha(D/'shift.py'),models=models,source='retrospective replay of seed 52009 lists from local Label Studio public API; simulated annotations. No test prediction for this branch.'))
    results={}
    for name,m in models.items():
        results[name]=measure(name,m,t.INITIAL if name=='cold' else A,v)
        print('measured',name,results[name]['val'],flush=True)
    write(A/'validations.json',dict(scores=results,lock=sha(A/'lock.json'),validation_ids=[p['id'] for p in v]))
    print('BRIDGE COMPLETE')
if __name__=='__main__':main()
