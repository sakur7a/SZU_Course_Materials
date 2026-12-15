"""From retained predictions to version ledgers, paired effects, and a validation-only deployment decision."""
from verify import *
import sys
def aggregate(rows,terms,group):
    items=defaultdict(list)
    for row in rows:items[tuple(row[g] for g in group)].append(row)
    return [dict(**dict(zip(group,k)),n=len(vals),**{t:float(np.mean([float(q[t]) for q in vals])) for t in terms}) for k,vals in items.items()]
def run(tag):
    root=D/tag
    data,plan,models=audit(tag)
    seeds=plan['seeds'];arms=plan.get('arms',['random','feedback']);legacy=tag=='repeat'
    perf=[];indiv=[];pairs=[];coverage=[];track=[];perpage=[]
    archive=read(root/'receipt.json')
    eligible=[]
    for split in ['val','test']:
        pages=data[split]
        def measure(seed,name):
            key='cold' if name=='cold' else (seed,name)
            directory=root/'pred'/('cold/cold' if key=='cold' else f'{seed}/{name}')
            rec=read(directory/'receipt.json');q=rec['model']
            rows=read(directory/(split+'.json'))
            m,x,fl=metrics(pages,rows,q['threshold'])
            assert np.allclose([m['p50'],m['p95']],[q[split]['p50_ms'],q[split]['p95_ms']])
            m.update(mib=(q['detector_bytes']+q['recognizer_bytes'])/1048576,threshold=q['threshold'])
            return m,x,fl
        m0,x0,fl0=measure('cold','cold')
        perf.append(dict(task=tag,split=split,round=0,seed=0,arm='cold',delta=0,**m0))
        prior={(a,z):(m0,x0,fl0) for a in arms for z in seeds}
        trajectory=defaultdict(list)
        for r in (1,2,3):
            cube=[]
            for arm in arms:
                layer=[]
                for z in seeds:
                    name=f'r{r}-{arm}'
                    p,v,fl=measure(z,name)
                    prev,xprev,prevfl=prior[arm,z]
                    ups=int((fl&~prevfl).sum());downs=int((prevfl&~fl).sum())
                    assert ups-downs==p['tp']-prev['tp']
                    perf.append(dict(task=tag,split=split,round=r,seed=z,arm=arm,
                        delta=(p['f1']-prev['f1'])*100,delta_ap=(p['map50']-prev['map50'])*100,delta_ocr=(p['ocr']-prev['ocr'])*100,
                        corrected=ups,regressed=downs,**p))
                    prior[arm,z]=p,v,fl
                    layer.append(v)
                    for page,vec in zip(pages,v):
                        perpage.append(dict(split=split,round=r,seed=z,arm=arm,id=page['id'],style=page['style'],topic=page.get('topic','mixed'),tp=int(vec[0]),pred=int(vec[1]),gt=int(vec[2])))
                    if split=='val' and arm=='feedback' and r==3:
                        passed=(p['gt']==240 and p['pages']==30 and p['map50']>=m0['map50'] and p['ocr']>=m0['ocr'] and p['p95']<=m0['p95']*1.2)
                        eligible.append(dict(seed=z,passed=passed,metrics=p))
                cube.append(layer)
            cube=np.asarray(cube)
            if split=='val':continue
            scopes=['all'] if legacy else ['all','backlog','arith','letter','style0','style1']
            for scope in scopes:
                val,sample=boot(cube,pages,tag,scope)
                trajectory[scope].append((val,sample))
                for left,right in [('feedback','random')]+([] if legacy else [('feedback','matched'),('matched','random')]):
                    q=comparison(tag,r,scope,arms,val,sample,left,right);pairs.append(q)
                    for j,seed in enumerate(seeds):indiv.append(dict(task=tag,round=r,scope=scope,seed=seed,left=left,right=right,
                        left_f1=val[arms.index(left),j],right_f1=val[arms.index(right),j],gap=q['seed_differences'][j]))
                w=np.ones(len(pages))
                for j,p in enumerate(pages):
                    if scope=='backlog':w[j]=4 if p['topic']=='arith' else 1
                    if scope in ('arith','letter'):w[j]=int(p['topic']==scope)
                    if scope.startswith('style'):w[j]=int(scope[-1])==p['style']
                coverage.append(dict(scope=scope,round=r,cold=float(ratio(w@x0)),**{a:val[i].mean() for i,a in enumerate(arms)}))
        if split=='test':
            # Secondary analysis: mean F1 across R1, R2 and R3, preserving identical seed and page draws.
            for scope,traj in trajectory.items():
                assert len(traj)==3
                val=np.mean([d[0] for d in traj],axis=0);sample=np.mean([d[1] for d in traj],axis=0)
                for left,right in [('feedback','random')]+([] if legacy else [('feedback','matched'),('matched','random')]):
                    q=comparison(tag,'R1-R3 mean',scope,arms,val,sample,left,right)
                    track.append(q)
        if split=='val':
            win=max((c for c in eligible if c['passed']),key=lambda a:(a['metrics']['f1'],-a['seed']),default=None)
            write(root/'gate.json',dict(protocol=archive['lock'],reference=m0,candidates=eligible,selected=win))
    csvout(root/'trajectory.csv',track)
    csvout(root/'byseed.csv',perf);csvout(root/'differences.csv',indiv);csvout(root/'paired.csv',pairs)
    csvout(root/'cases.csv',perpage);csvout(root/'by_topic.csv',coverage)
    rows=aggregate([r for r in perf if r['round']>0],['tp','pred','gt','extra','wrong','miss','map50','ocr','f1','p50','p95','mib','delta','delta_ap','delta_ocr','corrected','regressed'],['split','arm','round'])
    cold=[r for r in perf if r['round']==0]
    csvout(root/'ledger.csv',cold+rows)
    with (root/'choices.csv').open(encoding='utf-8-sig') as f:choices=list(csv.DictReader(f))
    comp=aggregate(choices,['new_pages','letters','new_unique','miss','wrong','extra'],['arm','round'])
    csvout(root/'acquired.csv',comp)
    write(root/'summary.json',dict(task=tag,cold=cold,ledger=rows,pairs=pairs,trajectory=track,subsets=coverage,acquired=comp,gate=read(root/'gate.json')))
    for q in pairs:
        if q['scope']=='all' or q['round']==3 and q['right']=='random' and q['left']=='feedback':
            print(q['scope'],q['round'],q['left'],q['right'],*[round(q[k],3) for k in ('left_f1','right_f1','gap','low','high','wins')],q['stable'])
if __name__=='__main__':run(sys.argv[1])
