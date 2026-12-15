"""Close a complete study before evaluating any of its test pages."""
import sys,hashlib,json,time,re,csv
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'code'))
import trial as t
from trial import sha,get,write
def split_names(R):
    plan=get(R/'plan.json')
    return plan['seeds'],plan.get('arms',['random','feedback'])
def chain(R):
    seeds,arms=split_names(R)
    return [(z,arm,R/str(z)/arm) for z in seeds for arm in arms]
def seal(R):
    import random
    import shift,repeat
    assert R.name in ('repeat','shift')
    legacy=R.name=='repeat'
    assert get(R/'plan.json')==(repeat.protocol() if legacy else shift.spec())
    base=t.init_model()
    source=get(t.INITIAL/'public_page_manifest.json')
    active=[q['id'] for q in source['cold']]
    if not legacy:
        source=get(D/'sheet/train.json')
        assert not any((D/'sheet/images').glob('v2-test-*.jpg'))
    ledger={}
    for z,arm,root in chain(R):
        path=root/f'{arm}_lock.json'
        models=get(path);assert models['cold']==base
        ledger[root.relative_to(R).as_posix()]=files={path.name:sha(path)}
        batch=8 if legacy else 4;epochs=80 if legacy else 16
        prev='cold';keys=active[:]
        for r in (1,2,3):
            name=f'r{r}-{arm}';m=models[name];par=models[prev]
            assert m==get(root/(name+'_done.json'))
            assert m['det']['init_sha256']==par['det']['sha256'] and m['ocr']['initialization_sha256']==par['ocr']['sha256']
            det=Path(m['det']['path']);ocr=Path(m['ocr']['checkpoint']);cfg=Path(m['ocr']['config'])
            assert sha(det)==m['det']['sha256'] and sha(ocr)==m['ocr']['sha256'] and sha(cfg)==m['ocr']['config_sha256']
            assert sha(ocr.parent/'Train.txt')==m['ocr']['train_list_sha256']
            assert len((det.parent/'detector_train.csv').read_text().strip().splitlines())==epochs+1
            assert m['det']['epochs']==epochs and m['ocr']['epochs']==(10 if legacy else 6)
            q=get(root/(name+'_pool.json'));sel=get(root/(name+'_selection.json'));pool=source[f'pool{r}']
            assert [k['id'] for k in pool]==[k['id'] for k in q]
            for v,p in zip(q,pool,strict=True):
                assert all(v[k]==j for k,j in t.page_counts(p,v['predictions']).items())
            if legacy:chosen=t.select_round(q,z+r,arm)
            else:
                ids={p['id']:p for p in pool}
                quota=None
                if arm=='matched':
                    other=get(root.parent/'feedback'/f'r{r}-feedback_selection.json')
                    quota=t.Counter((ids[p]['style'],ids[p]['topic']) for p in other['added'])
                chosen=shift.layout(ids,q,arm,random.Random(z+r*1000+90000*(arm=='matched')),quota)
            keys+=chosen
            assert sel['previous']==prev and sel['training_pages']==keys and sel['added']==chosen
            assert len(keys)==len(set(keys))==30+(30 if legacy else 6)*r
            n=240+(240 if legacy else 48)*r
            rows=[x.split('\t')[0] for x in (ocr.parent/'Train.txt').read_text().splitlines()]
            assert len(rows)==n and {Path(f).stem.rsplit('-',1)[0] for f in rows}==set(keys)
            log=(ocr.parent/'train.log').read_text(errors='replace')
            steps={int(i):int(j) for i,j in re.findall(r'epoch: \[(\d+)/\d+\], global_step: (\d+)',log)}
            assert steps=={i:i*n//16 for i in range(1,m['ocr']['epochs']+1)},(steps,name)
            assert not re.search(r'loss:\s*(NaN|nan|inf)',log)
            for item in [det,ocr,cfg,det.parent/'detector_train.csv',ocr.parent/'Train.txt',ocr.parent/'Eval.txt',ocr.parent/'train.log']+[root/(name+'_'+f+'.json') for f in ['selection','pool','calibration','det','done']]:
                files[item.relative_to(root).as_posix()]=sha(item)
            prev=name
        print(z,arm,'verified',flush=True)
    write(R/'sealed.json',dict(plan=sha(R/'plan.json'),script=sha(Path(__file__)),binding=sha(D/'binding.sha256'),
       evaluation=sha(D/'evaluate.py'),files=ledger,time=time.time()))
    print('SEALED',R.name,sha(R/'sealed.json'),flush=True)
if __name__=='__main__':seal(D/sys.argv[1])
