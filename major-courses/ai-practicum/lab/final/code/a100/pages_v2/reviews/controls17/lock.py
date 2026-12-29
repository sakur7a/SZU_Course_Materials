from study import *
from collections import Counter
import re
def main():
 check();assert plan()==get(A/'plan.json') and not (A/'sealed.json').exists()
 train=get(D/'sheet/train.json');base=get(t.INITIAL/'public_page_manifest.json')['cold'];origin=t.init_model()
 hashes={}
 for z in SEEDS:
  for arm in ARMS:
   root=R/str(z)/arm;lock=root/(arm+'_lock.json');models=get(lock);assert models['cold']==origin
   ledger=hashes[str(z)+'/'+arm]={lock.name:sha(lock)}
   active=[p['id'] for p in base];prev='cold'
   for r in [1,2,3]:
    k=f'r{r}-{arm}';m=models[k];parent=models[prev]
    assert m==get(root/(k+'_done.json'))
    assert m['det']['init_sha256']==parent['det']['sha256'] and m['ocr']['initialization_sha256']==parent['ocr']['sha256']
    pool=train[f'pool{r}'];ids={p['id']:p for p in pool};obs=get(root/(k+'_pool.json'))
    assert len(obs)==len(pool)==50
    for q,p in zip(obs,pool,strict=True):
        assert q['id']==p['id'] and all(q[x]==v for x,v in t.page_counts(p,q['predictions']).items())
    sel=get(root/(k+'_selection.json'))
    add,dec=layout(ids,obs,arm,z,r);active+=add
    assert sel['pool']==sha(root/(k+'_pool.json')) and sel['training_pages']==active and sel['decisions']==dec and sel['added']==add
    assert len(set(active))==30+6*r and Counter(ids[x]['style'] for x in add)=={0:3,1:3}
    det=Path(m['det']['path']);ocr=Path(m['ocr']['checkpoint']);cfg=Path(m['ocr']['config'])
    assert sha(det)==m['det']['sha256'] and sha(ocr)==m['ocr']['sha256'] and sha(cfg)==m['ocr']['config_sha256']
    assert sha(ocr.parent/'Train.txt')==m['ocr']['train_list_sha256']
    assert len((det.parent/'detector_train.csv').read_text().strip().splitlines())==17
    log=(ocr.parent/'train.log').read_text(errors='ignore')
    assert max(int(j) for j in re.findall(r'global_step: (\d+)',log))==(90+18*r)
    for f in [det,ocr,cfg,ocr.parent/'Train.txt',ocr.parent/'train.log',det.parent/'detector_train.csv']+[root/(k+'_'+s+'.json') for s in ['selection','calibration','pool','done','det']]:
        ledger[f.relative_to(root).as_posix()]=sha(f)
    prev=k
   print('VERIFIED',z,arm,flush=True)
 write(A/'sealed.json',dict(files=hashes,plan=sha(A/'plan.json'),time=time.time()))
if __name__=='__main__':main()
