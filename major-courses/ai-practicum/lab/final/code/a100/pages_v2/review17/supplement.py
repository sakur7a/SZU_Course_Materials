"""Paired conditional sensitivity checks. No smoothing of the original results."""
from audit_stats import *
def main():
    t=read(S/'budget.json')
    with (S/'budget_by_seed.csv').open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
    for group in t:
        n,k=group.split('-')
        rows=[r for r in raw if r['group']==n and r['arm']==k]
        assert len(rows)==(12 if n=='shift' else 16)*3
    cube=np.load(S/'r3.npy')
    names=['random','quota','prior']+(ARMS if cube.shape[0]>3 else [])
    # Model draws share a seed and pages. Compare each pair on the same reweighted pages.
    # Per-topic totals are bootstrapped separately and recombined before taking F1.
    index={(l,s):[i for i,p in enumerate(v) if p['style']==s and p['topic']==l] for l in ('arith','letter') for s in (0,1)}
    assert all(len(ids)==12 for ids in index.values())
    raw_t=np.stack([cube[:,:,np.r_[index[l,0],index[l,1]]].sum(axis=2) for l in ('arith','letter')])
    rng=np.random.default_rng(287550);k=len(names)
    samples=[]
    for _ in range(40):
        sel=rng.integers(16,size=(250,16));parts=[]
        sampled={(t,j):rng.choice(index[t,j],size=(250,12),replace=True) for t,j in dict.fromkeys((p['topic'],p['style']) for p in v)}
        for l in ['arith','letter']:
            pick=np.column_stack([sampled[l,s] for s in (0,1)])
            weights=np.bincount((pick+np.arange(250)[:,None]*48).ravel(),minlength=250*48).reshape(250,48)
            vals=(weights@cube.transpose(2,0,1,3).reshape(48,-1)).reshape(250,k,16,3)
            parts.append(np.take_along_axis(vals,sel[:,None,:,None],axis=2).astype(np.int32))
        samples.append(np.stack(parts))
    rep=np.concatenate(samples,axis=1);del samples
    pairs=[]
    for j in range(0,101,5):
        val=ratio(raw_t[0]*(100-j)+raw_t[1]*j)
        draws=ratio(rep[0]*(100-j)+rep[1]*j).mean(2)
        for left,right in [('quota','random'),('prior','random'),('quota','prior')]+([('quota','lottery'),('quota','proportion'),('sparse','lottery')] if k>3 else []):
            l=names.index(left);r=names.index(right);lo,hi=np.percentile(draws[:,l]-draws[:,r],[2.5,97.5])
            pairs.append(dict(letter_pct=j,left=left,right=right,meanA=val[l].mean(),meanB=val[r].mean(),diff=(val[l]-val[r]).mean(),low=lo,high=hi,wins=sum(val[l]>val[r])))
    csvout(S/'prevalence.csv',pairs)
    print('weighted scores',[(p['letter_pct'],round(p['diff'],2),round(p['low'],2)) for p in pairs if p['right']=='random' and p['left']=='quota' and p['letter_pct'] in (0,20,35,40,50,70,100)])
    # Direct correction and regression counts, no assumption of equal annotation time.
    rows=[]
    for group in ('repeat','shift','confirm','new'):
        if group=='new' and k==3:continue
        sets=read(D/group/'plan.json') if group!='new' else read(C/'plan.json')
        for arm in sets.get('arms',['random','feedback']):
            for z in sets['seeds']:
                prev=None
                for r in [1,2,3]:
                    folder=(C if group=='new' else D/group)/'pred'/str(z)/f'r{r}-{arm}'
                    obs=read(folder/'test.json')
                    test=orig['test'] if group=='repeat' else m['test'] if group=='shift' else v
                    if r==1:
                        base=D/('confirm' if group=='new' else group)/'pred/cold/cold/test.json'
                        prev=np.array([tally(p,s)[1] for p,s in zip(test,read(base))],dtype=object)
                    oldflags=prev;nowflags=[]
                    for i,(p,q) in enumerate(zip(test,obs)):
                        st,flags=tally(p,q);nowflags.append(flags)
                        b=np.asarray(oldflags[i],bool)
                        rows.append(dict(task=group,arm=arm,seed=z,round=r,page=p['id'],style=p['style'],topic=p.get('topic','mixed'),**st,
                             exact=int(st['tp']==st['gt']==st['pred']),corrected=int((flags&~b).sum()),regressed=int((b&~flags).sum())))
                    prev=nowflags
    agg=[]
    for key in dict.fromkeys((r['task'],r['arm'],r['round']) for r in rows):
        cur=[r for r in rows if (r['task'],r['arm'],r['round'])==key]
        n=len(set(r['seed'] for r in cur))
        agg.append(dict(task=key[0],arm=key[1],round=key[2],seeds=n,pages=len(cur)//n,questions=sum(r['gt'] for r in cur)//n,
            **{k:sum(r[k]for r in cur)/n for k in ['tp','wrong','miss','extra','exact','corrected','regressed']},
            page_average=np.mean([200*r['tp']/(r['pred']+r['gt']) for r in cur])))
    csvout(S/'transitions.csv',agg)
    print('exact pages',[(x['task'],x['arm'],x['exact']) for x in agg if x['round']==3])
if __name__=='__main__':main()
