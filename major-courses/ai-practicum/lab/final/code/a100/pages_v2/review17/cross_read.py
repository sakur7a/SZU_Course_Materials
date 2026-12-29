"""Compute a symmetric two-component contrast on nine within-seed detector x OCR pairs.
Unit = page, grouped by layout and topic; head and detector are separate interventions at inference."""
from audit_stats import *
def crossed():
    plan=read(A/'cross_plan.json');names=plan['arms'];assert names==['random','quota','prior']
    assert plan['script']==sha(A/'cross.py')
    cube=[];errors=[];checks=0;changed=0
    for d in names:
        for o in names:
            layers=[]
            for seed in SEEDS:
                base=D/'confirm/pred'/str(seed)/('r3-'+d)
                f=base/'test.json';assert plan['detections'][str(seed)][d]==sha(f)
                raw=read(f)[:48];sub=A/'crossed'/str(seed)
                rec=read(sub/'record.json');q=sub/f'{d}--{o}.json'
                assert sha(q)==rec['outputs'][q.name] and rec['plan']==sha(A/'cross_plan.json')
                assert rec['ocr'][o]==read(D/'confirm/pred'/str(seed)/('r3-'+o)/'receipt.json')['model']['ocr_sha256']
                which=read(q);assert len(which)==len(v)
                hits=[]
                for p,r,strings in zip(v,raw,which,strict=True):
                    obs=r['predictions']
                    if o==d:
                        checks+=len(obs)
                        changed+=sum(t['prediction']!=s for t,s in zip(obs,strings,strict=True))
                    new=[dict(box=t['box'],prediction=s,score=t['score']) for t,s in zip(obs,strings,strict=True)]
                    z,_=tally(p,dict(id=r['id'],predictions=new))
                    hits.append([z['tp'],z['pred'],z['gt']])
                    errors.append(dict(seed=seed,page=p['id'],detector=d,recognizer=o,**z))
                layers.append(hits)
            cube.append(layers)
    a=np.array(cube);print('diagonal strings',checks,'mismatch',changed)
    csvout(S/'cross_counts.csv',errors)
    res=[];score=[]
    def comb(l,r,scope):
        val,draws=boot(a,v,'cross',scope)
        x=names.index(l);y=names.index(r)
        idx=[3*y+y,3*x+y,3*y+x,3*x+x]
        for j,k in enumerate(idx):
            score.append(dict(left=l,right=r,scope=scope,detector=names[k//3],ocr=names[k%3],f1=val[k].mean()))
        # first coordinate = detector including threshold; second coordinate = recognizer.
        # split the interaction symmetrically over both possible orders.
        effects={'total':[-1,0,0,1],'detector':[-.5,.5,-.5,.5],'ocr':[-.5,-.5,.5,.5],'interaction':[1,-1,-1,1],
                 'detector_only':[-1,1,0,0],'ocr_only':[-1,0,1,0]}
        av=[]
        for label,co in effects.items():
            point=np.array(co)@val[idx];sample=draws[:,idx]@co
            lo,hi=np.percentile(sample,[2.5,97.5])
            res.append(dict(left=l,right=r,scope=scope,component=label,mean=point.mean(),low=lo,high=hi,wins=int((point>0).sum()),n=len(point)))
            av.append(point.mean())
        assert abs(av[0]-av[1]-av[2])<1e-8
    for scope in ['all','arith','letter','backlog']:
        for left,right in [('quota','random'),('quota','prior'),('prior','random')]:comb(left,right,scope)
    csvout(S/'component_effects.csv',res);csvout(S/'component_matrix.csv',score)
    write(S/'cross_check.json',dict(diagonal_boxes=checks,different_text=changed))
    for v0 in res[:12]:print(v0['left'],v0['right'],v0['component'],*[round(v0[k],4) for k in ['mean','low','high']])
    if not changed:
        base=read(D/'confirm/summary.json')
        for x in res:
            if x['component']=='total':
                row=next(q for q in base['pairs'] if q['panel']=='fresh' and q['scope']==x['scope'] and q['left']==x['left'] and q['right']==x['right'] and q['round']==3)
                assert abs(row['gap']-x['mean'])<1e-8
if __name__=='__main__':crossed()
