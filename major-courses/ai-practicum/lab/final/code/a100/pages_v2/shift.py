"""New whole-page shift study. Never import a test manifest, image, or label in training."""
from pathlib import Path
from collections import Counter
import sys,os,random,inspect,tempfile,math,shutil,time,json
D=Path(__file__).resolve().parent;W=D.parent;R=D/'shift';R.mkdir(exist_ok=True)
sys.path.insert(0,str(W/'code'))
import trial as t
from trial import get,sha,write
SEEDS=[52009,52021,52027,52051,52057,52067,52069,52081,52103,52121,52127,52147]
ARMS=['random','feedback','matched']
def spec():
    q=get(D/'sheet/freeze.json')
    assert sha(D/'sheet/train.json')==q['train'] and sha(D/'sheet/test_ids.json')==q['test']
    return dict(freeze=q,
      task='Fresh HME100K full-page exercises, frozen R0 from 30 arithmetic pages. 8 handwritten targets per new sheet. Two layouts with equal page quotas.',
      purpose='Measure benefit of actual error flags when adding a minority letter-containing topic to an arithmetic backlog. Simulated complete reports. No transfer of test truth to the trainer.',
      split='Each of three pools has 50 pages (40 numeric,10 letter); per layout 20+5. Validation 30 pages and held-out 160 with balanced topics and equal layouts.',
      primary='R3 paired whole-page end-to-end micro F1 difference (feedback - uniform within layout) on topic-balanced holdout. 10000 crossed seed and within-(topic, layout) paired page bootstrap draws. Fixed random stream 287550 for bootstrap.',
      stability='Stable at endpoint requires >=10/12 positive per-seed differences, lower 95% percentile interval >0, no missing seeds. All-round stability requires same rule at each R1-R3. Report individual rounds, no claiming general stability if only a subgroup passes.',
      secondary='Report full E2E F1 also at original pool proportions 80/20 (counts weighted 4:1); numeric-only; letter-only; difference vs matched. Secondary supportive results, not replacements for the primary.',
      policy=dict(random='uniform random 3 pages/layout without replacement',feedback='top 3 total mistakes/layout, random tie; count missed, extra, mismatched. No topic metadata.',
        matched='separate uniform sample conditional on the topic-by-layout counts acquired by feedback. Uses topic metadata; diagnostic to isolate coverage.'),
      seeds=SEEDS,arms=ARMS,epochs=dict(yolo=16,ocr=6),batch=dict(yolo=4,ocr=16),lr=dict(yolo=.00032,ocr=.00003),
      steps=dict(det=[144,176,192],ocr=[108,126,144]),seed_rule='base+round for training, base+1000*round for sampling; matched adds 90000 for independent draw.',
      gate='All checkpoints scored. YOLO validation-selected detector with validation-calibrated operating threshold, PP-OCRv5 fixed final. No checkpoint picking from holdout.',
      deployment='Candidate selected by highest validation F1 among R3 feedback models passing original same-environment coverage, mAP, OCR and P95 gates vs R0. No test-based release. Isolated classroom environment.',
      version=dict(original=t.LOCK,code={p.name:sha(p) for p in [Path(t.__file__),D/'guard.py',D/'bound.py',D/'shift.py',D/'paddle-bound']}))
def layout(ids,rows,arm,rng,quota=None):
    result=[]
    for j in (0,1):
        part=sorted((q for q in rows if q['style']==j),key=lambda q:q['id']);assert len(part)==25
        rng.shuffle(part)
        if arm=='feedback':part.sort(key=lambda q:sum(q[k] for k in ('miss','wrong','extra')),reverse=True)
        if arm=='matched':
            for topic in ('arith','letter'):
                bucket=[q for q in part if ids[q['id']]['topic']==topic]
                result.extend(q['id'] for q in bucket[:quota[j,topic]])
        else:result.extend(q['id'] for q in part[:3])
    assert len(set(result))==len(result)==6
    return sorted(result)
def yolo_recipe():
    source=inspect.getsource(t.yolo_train)
    for before,after in [('batch=8','batch=4'),('lr0=.001','lr0=.00032')]:
        assert source.count(before)==1;source=source.replace(before,after)
    ns=dict(vars(t));exec(compile(source,'yolo_v2','exec'),ns)
    return ns['yolo_train'],source
def setup(root):
    assert sha(t.INITIAL/'public_page_manifest.json')==get(t.INITIAL/'page_model_lock.json')['cohorts_sha256']
    datasets=get(D/'sheet/train.json')
    assert set(datasets)=={'pool1','pool2','pool3','val'}
    datasets['cold']=get(t.INITIAL/'public_page_manifest.json')['cold']
    for tag,rows in datasets.items():
        origin=W/'data/pages' if tag=='cold' else D/'sheet'
        for q in rows:
            for x,ext in [('images','.jpg'),('labels','.txt')]:
                rel=Path(x)/(q['id']+ext);f=root/'inputs'/rel
                f.parent.mkdir(parents=True,exist_ok=True)
                if not f.exists():shutil.copyfile(origin/rel,f)
                if x=='images':
                    assert sha(f)==q['sha256'];q['path']=str(f)
                else:
                    lines=''.join(f"0 {(a+c)/1536:.8f} {(b+d)/1536:.8f} {(c-a)/768:.8f} {(d-b)/768:.8f}\n" for a,b,c,d in [v['box'] for v in q['blocks']])
                    assert f.read_text(encoding='utf8')==lines
    return datasets
def main(idx,arm):
    import torch
    torch.cuda.set_per_process_memory_fraction(.10,0)
    assert arm in ARMS and get(R/'plan.json')==spec()
    z=SEEDS[idx];base=R/str(z);root=base/arm
    root.mkdir(parents=True,exist_ok=True);t.OUT=root;t.TEMP=root/'work';t.MODE=arm
    t.TEMP.mkdir(exist_ok=True)
    write(root/'machine.json',t.hardware())
    data=setup(root)
    yolo,source=yolo_recipe()
    (root/'yolo_recipe.txt').write_text(source)
    val=data['val'];gold=t.boxed_rows(val,'val')
    active=list(data['cold']);models={'cold':t.init_model()};prev='cold'
    for r in [1,2,3]:
        name=f'r{r}-{arm}';seed=z+r
        pool=data[f'pool{r}'];ids={q['id']:q for q in pool}
        m=models[prev]
        assert sha(m['det']['path'])==m['det']['sha256'] and sha(m['ocr']['checkpoint'])==m['ocr']['sha256']
        signals=root/(name+'_pool.json')
        if not signals.exists():t.score_pages(m,pool,name+'_pool')
        observed=get(signals)
        allowed=['id','style']+(['miss','extra','wrong'] if arm=='feedback' else [])
        rows=[{k:q[k] for k in allowed} for q in observed]
        quota=None
        if arm=='matched':
            counter=get(base/'feedback'/f'r{r}-feedback_selection.json')
            quota=Counter((ids[q]['style'],ids[q]['topic']) for q in counter['added'])
        add=layout(ids,rows,arm,random.Random(z+r*1000+90000*(arm=='matched')),quota)
        active.extend(ids[q] for q in add)
        assert len(active)==30+6*r and sum(len(p['blocks']) for p in active)==240+48*r
        sel=dict(previous=prev,added=add,training_pages=[p['id'] for p in active],pool=sha(signals),parent=[m['det']['sha256'],m['ocr']['sha256']])
        p=root/(name+'_selection.json')
        if p.exists():assert get(p)==sel
        else:write(p,sel)
        done=root/f'{name}_done.json'
        if not done.exists():
            detfile=root/f'{name}_det.json'
            if detfile.exists():det=get(detfile)
            else:
                # A separate disposable scratch per training stage avoids retaining optimizer states.
                tmp=t.TEMP
                with tempfile.TemporaryDirectory(dir=tmp) as scratch:
                    t.TEMP=Path(scratch)
                    try:
                        fun,_=yolo_recipe()
                        det=t.calibrate(name,fun(name,active,val,Path(m['det']['path']),16,seed),val)
                    finally:t.TEMP=tmp
                write(detfile,det)
            assert sha(det['path'])==det['sha256']
            tr=t.boxed_rows(active,'gold')
            tmp=t.TEMP
            with tempfile.TemporaryDirectory(dir=tmp) as scratch:
                t.TEMP=Path(scratch)
                try:ocr=t.train(name,tr,gold,Path(m['ocr']['checkpoint']),6,.00003,seed)
                finally:t.TEMP=tmp
            assert ocr['steps_per_epoch']*6==spec()['steps']['ocr'][r-1]
            write(done,dict(ocr=ocr,det=det))
        models[name]=get(done);prev=name
        assert models[name]['det']['init_sha256']==m['det']['sha256'] and models[name]['ocr']['initialization_sha256']==m['ocr']['sha256']
        print('FITTED',z,arm,r,time.ctime(),flush=True)
    write(root/(arm+'_lock.json'),models)
    print('LOCKED',z,arm,time.ctime(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        assert not (R/'plan.json').exists()
        write(R/'plan.json',spec());print(sha(R/'plan.json'))
    else:main(int(sys.argv[1]),sys.argv[2])
