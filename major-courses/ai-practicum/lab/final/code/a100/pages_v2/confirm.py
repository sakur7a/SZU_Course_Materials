"""Autonomous quota confirmation. Never import a test manifest, image, or label in training."""
from pathlib import Path
from collections import Counter
import sys,os,random,inspect,tempfile,math,shutil,time,json
D=Path(__file__).resolve().parent;W=D.parent;R=D/'confirm';R.mkdir(exist_ok=True)
sys.path.insert(0,str(W/'code'))
import trial as t
from trial import get,sha,write
SEEDS=[610001+101*j for j in range(16)]
ARMS=['random','quota','prior']
def spec():
    q=get(D/'sheet/freeze.json')
    assert sha(D/'sheet/train.json')==q['train'] and sha(D/'sheet/test_ids.json')==q['test']
    extra=get(D/'reserve/protocol.json')
    assert extra['master']==q['manifest'] and extra['images']==sha(D/'reserve/ids.json')
    return dict(freeze=q,reserve=extra,seeds=SEEDS,arms=ARMS,
       design="Independent confirmation after inspecting the matched diagnostic. SAME three candidate batches and R0. New seeds. Each branch always predicts candidates using its OWN parent.",
       primary="Autonomous quota vs uniform at R3, new 48 never-used pages (24+24), E2E micro F1 in pp. 10k paired crossed seed/page draws within topic x layout. Seed 287550. No test-based model selection.",
       secondary="R1 and R2 on the 48; reused 160, 4:1 reweighted, within-topic; fixed subject balance vs adaptive. 160 is NOT independent; do not pool for primary estimates.",
       stability="For a stable endpoint require at least 13/16 positive pairs AND lower paired 95% interval >0. All-round consistency requires each of three rounds to meet it. No replacing the previous direct feedback comparison.",
       recipe="Same YOLO26n 16 epochs batch4 lr .00032 and PP-OCRv5 6 epochs batch16 lr .00003 as shift.py; same 3 each layout, 6 pages per round, 8 boxes each. Teacher-provided numeric/letter worksheet tag simulated from public classification.",
       policy=dict(random="shuffle within layout; no feedback or topic tags",
                   quota="Within each layout use topic composition of self-parent three most reported pages, ties by seeded shuffle. Independently sample uniform pages within each resulting cell.",
                   prior="Fixed 3 numeric and 3 letter pages, unpaired extra per layout alternates with seed and round. Does not read error flags."),
       version=dict(original=t.LOCK,code={p.name:sha(p) for p in [Path(t.__file__),D/'guard.py',D/'bound.py',D/'confirm.py',D/'paddle-bound']}),
       steps=dict(det=[144,176,192],ocr=[108,126,144]))
def layout(ids,rows,arm,seed,r):
    rnd=random.Random(seed+r*1000)
    lottery=random.Random(seed+r*1000+90000)
    result=[];decisions=[]
    for j in (0,1):
        part=sorted((q for q in rows if q['style']==j),key=lambda q:q['id'])
        assert len(part)==25
        rnd.shuffle(part)
        if arm=='random':
            result.extend(q['id'] for q in part[:3])
            continue
        if arm=='quota':
            part.sort(key=lambda q:sum(q[k] for k in ('miss','wrong','extra')),reverse=True)
            count=sum(ids[q['id']]['topic']=='letter' for q in part[:3])
            heads=[q['id'] for q in part[:3]]
        else:
            count=1+((seed+r+j)%2);heads=[]
        decisions.append(dict(style=j,letter=count,heads=heads))
        options=sorted(q['id'] for q in rows if q['style']==j);lottery.shuffle(options)
        for tag,amount in [('arith',3-count),('letter',count)]:
            result.extend([k for k in options if ids[k]['topic']==tag][:amount])
    assert len(set(result))==len(result)==6
    return sorted(result),decisions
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
        allowed=['id','style']+(['miss','extra','wrong'] if arm=='quota' else [])
        rows=[{k:q[k] for k in allowed} for q in observed]
        add,decisions=layout(ids,rows,arm,z,r)
        active.extend(ids[q] for q in add)
        assert len(active)==30+6*r and sum(len(p['blocks']) for p in active)==240+48*r
        sel=dict(previous=prev,decisions=decisions,added=add,training_pages=[p['id'] for p in active],pool=sha(signals),parent=[m['det']['sha256'],m['ocr']['sha256']])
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
