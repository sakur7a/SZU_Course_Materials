"""Rerun original and new predictions; schema and statistical units follow the original estimand."""
from audit_stats import *
from math import comb
from statistics import mean
def suppress(items):
    kept=[]
    for v0 in sorted(items,key=lambda z:-z['score']):
        if all(iou(v0['box'],d['box'])<.8 for d in kept):kept.append(v0)
    return kept
def predict(folder,m,lim=48):
    r=read(folder/'receipt.json');f=folder/'test.json'
    assert r.get('result',r.get('outputs',{}).get('test.json'))==sha(f)
    assert r['model']['det_sha256']==m['det']['sha256'] and r['model']['ocr_sha256']==m['ocr']['sha256']
    assert r['model']['threshold']==m['det']['threshold']
    rows=read(f)[:lim]
    assert len(rows)==lim
    return rows,m['det']['threshold']
def one(pages,obs,th,mode):
    def transform(row):
        # Fixed-score sensitivity uses only higher thresholds for which OCR is already available.
        items=row['predictions']
        if mode.startswith('fixed'):
            f=float(mode[5:])
            assert th<=f
            items=[q for q in items if q['score']>=f]
        if mode=='dedup':items=suppress(items)
        return dict(id=row['id'],predictions=items)
    z=[]
    for page,row in zip(pages,obs,strict=True):
        assert [(b['box'],b['score']) for b in row['proposals'] if b['score']>=th]==[(b['box'],b['score']) for b in row['predictions']]
        stats,_=tally(page,transform(row))
        z.append([stats['tp'],stats['pred'],stats['gt']])
    return np.array(z)
def load_arm(tag,arm,r):
    path=A/'out' if tag=='shift' else (C if tag=='new' else D/tag)/'pred'
    root,k=modelset(tag,arm,r);seeds=SEEDS if tag!='shift' else read(A/'protocol.json')['seeds']
    items=[]
    for z in seeds:
        model=read(root/str(z)/arm/(arm+'_lock.json'))[k]
        if tag=='shift':assert read(path/str(z)/k/'receipt.json')['protocol']==sha(A/'protocol.json')
        items.append(predict(path/str(z)/k,model))
    return items
def stats(vals,bootvals):
    lo,hi=np.percentile(bootvals,[2.5,97.5])
    return dict(delta=float(vals.mean()),low=float(lo),high=float(hi),wins=int(sum(vals>0)),pairs=len(vals))
def compare(cube,pages,names,keys,meta,scope='all'):
    val,reps=boot(cube,pages,'audit',scope);out=[]
    if 'lottery' in names:
        a,b=names.index('lottery'),names.index('random')
        val=np.concatenate([val,[(val[a]+val[b])/2]])
        reps=np.column_stack([reps,(reps[:,a]+reps[:,b])/2]);names=names+['mean_random']
    for l,r in keys:
        i=names.index(l);j=names.index(r);d=val[i]-val[j];q=reps[:,i]-reps[:,j]
        st=stats(d,q)
        low_sim,high_sim=np.percentile(q,[2.5/len(keys),100-2.5/len(keys)])
        out.append(dict(**meta,scope=scope,left=l,right=r,left_f1=val[i].mean(),right_f1=val[j].mean(),**st,
               corrected_lower=low_sim,corrected_upper=high_sim,comparison_family=len(keys),
               stable=bool(st['low']>0 and st['wins']/len(d)>=.8),gaps='|'.join(map(str,d))))
    return out
def outofsample():
    path=A/'out'/'deployment';models=read(A/'system/models.json')
    assert sha(A/'system/models.json')==read(A/'protocol.json')['live']
    stamp=read(A/'system/server.json')
    assert stamp['best']=='ocr-only' and stamp['source_model']==models['ocr-only']['ocr']['sha256']
    names=['parent','parent-nms','ocr-only']
    scores=[];alarms=[];cube=[];allpred={};flags=[]
    for name in names:
        f=path/name;assert read(f/'receipt.json')['protocol']==sha(A/'protocol.json')
        obs,th=predict(f,models[name])
        score,counts,fl=metrics(v,obs,th)
        scores.append(dict(arm=name,**score));flags.append(fl)
        cube.append(counts);allpred[name]=obs
    for i,p in enumerate(v):
        def boxes(tag):return [x['box'] for x in allpred[tag][i]['predictions']]
        assert boxes(names[1])==boxes(names[2])
        assert [x['box'] for x in suppress(allpred[names[0]][i]['predictions'])]==boxes(names[1])
        j=slice(i*8,i*8+8)
        alarms.append(dict(page=p['id'],topic=p['topic'],style=p['style'],
             raw_boxes=len(boxes(names[0])),retained=len(boxes(names[1])),
             tp0=int(sum(flags[0][j])),tp1=int(sum(flags[1][j])),tp2=int(sum(flags[2][j])),
             fixes=int((flags[2][j]&~flags[1][j]).sum()),losses=int((flags[1][j]&~flags[2][j]).sum())))
    keys=[('parent-nms','parent'),('ocr-only','parent-nms'),('ocr-only','parent')]
    checks=[]
    for sc in ['all','backlog','letter','arith']:
        checks+=compare(np.asarray(cube)[:,None,:,:],v,names,keys,dict(tag='one_release'),sc)
    for q in checks:
        for k in ['stable','wins','gaps']:q.pop(k,None) # A single version pair has only page sampling uncertainty.
    csvout(S/'release_pages.csv',alarms);csvout(S/'release_metrics.csv',scores);csvout(S/'release_intervals.csv',checks)
    print('repairs',sum(a['fixes'] for a in alarms),'regressions',sum(a['losses'] for a in alarms))
    for q in checks[:3]:print(q['left'],q['right'],[round(float(q[k]),3) for k in ('delta','low','high','corrected_lower','corrected_upper')])
    return checks
def main(extra):
    outofsample()
    before=read(D/'confirm/summary.json')
    chk=[]
    for n in range(1,4):
        arms=['random','quota','prior']+(ARMS if extra else [])
        data=[load_arm('new' if arm in ARMS else 'confirm',arm,n) for arm in arms]
        for mode in ['native','fixed0.4','fixed0.5','dedup']:
            eligible=3 if (mode=='fixed0.4' and max(th for group in data for rows,th in group)>.4) else len(arms)
            cube=np.array([[one(v,rows,t,mode) for rows,t in items] for items in data[:eligible]])
            keys=[('quota','random'),('prior','random'),('quota','prior')]
            if eligible>3:keys+=[('quota','lottery'),('quota','proportion'),('sparse','lottery'),('sparse','quota'),('quota','mean_random'),('proportion','lottery'),('prior','lottery')]
            if mode=='native' and n==3:np.save(S/'r3.npy',cube)
            for sc in (['all','backlog','letter','arith','style0','style1'] if mode=='native' else ['all']):
                result=compare(cube,v,arms[:eligible],keys,dict(tag='paired',round=n,mode=mode),sc)
                chk+=result
                if mode=='native':
                    r0=next(q for q in before['pairs'] if q['panel']=='fresh' and q['scope']==sc and q['left']=='quota' and q['right']=='random' and q['round']==n)
                    assert np.allclose([result[0][k] for k in ('delta','low','high')],[r0[k] for k in ('gap','low','high')])
    names=['random','feedback','matched']
    dat=[load_arm('shift',arm,3) for arm in names]
    raw=np.array([[one(v,z,t,'native') for z,t in items] for items in dat])
    chk+=compare(raw,v,names,[('matched','random'),('feedback','random'),('feedback','matched')],dict(tag='other12',round=3,mode='native'))
    main=np.load(S/'r3.npy')
    a,b=ratio(main.sum(2)),ratio(raw.sum(2))
    mean28=float((a[0].sum()+b[0].sum())/28)
    print('28 random',mean28,'unpaired descriptive difference',float(a[1].mean()-mean28))
    # Combined mean uses both batches of available random draws descriptively only.
    # This is not a 28-pair experiment and is not used to declare stability.
    csvout(S/'paired_review.csv',chk)
    for q in chk:
        if q['round']==3 and q['scope']=='all' and (q['mode']=='native' or q['left']=='quota' and q['right']=='random'):
            print(q['tag'],q['mode'],q['left'],q['right'],*[round(float(q[k]),3) for k in ['left_f1','right_f1','delta','low','high','wins','corrected_lower']])
    write(S/'combined_descriptive.json',dict(n_confirm=16,n_additional=12,random28=mean28,difference=float(a[1].mean()-mean28)))
if __name__=='__main__':main('--new' in sys.argv)
