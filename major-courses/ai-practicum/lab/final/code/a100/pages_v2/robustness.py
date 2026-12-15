"""Additional diagnostics after the primary test was finished; frozen models and scores unchanged."""
from public_tables import *

def run():
    root=D/'confirm'
    plan=read(root/'plan.json')
    seeds=plan['seeds']
    arms=['quota','random']
    data=source(root/'cases.csv')
    acc=read(root/'summary.json')
    rec=[]
    for r in (1,2,3):
        rows=[q for q in data if q['panel']=='fresh' and int(q['round'])==r and q['arm'] in arms]
        ids=list(dict.fromkeys(q['page'] for q in rows))
        assert len(ids)==48 and len(rows)==48*16*2
        labels={q['page']:(q['topic'],int(q['style'])) for q in rows}
        assert set(Counter(labels.values()).values())=={12}
        pages=[dict(topic=labels[i][0],style=labels[i][1],blocks=[None]*8) for i in ids]
        values=np.full((2,16,48,3),-1,dtype=np.int64)
        for q in rows:
            slot=values[arms.index(q['arm']),seeds.index(int(q['seed'])),ids.index(q['page'])]
            assert (slot==-1).all() and int(q['gt'])==8
            slot[:]=[int(q[k]) for k in ('tp','pred','gt')]
        assert (values>=0).all()
        scores,raw=boot(values,pages,'confirm','all')
        dif=scores[0]-scores[1]
        series=raw[:,0]-raw[:,1]
        base=next(q for q in acc['pairs'] if q['scope']=='all' and q['panel']=='fresh' and q['round']==r and q['left']=='quota' and q['right']=='random')
        assert np.allclose(dif,base['seed_differences'],atol=1e-9)
        assert np.allclose(np.percentile(series,[2.5,97.5]),[base['low'],base['high']],atol=1e-9)
        low,high=np.percentile(series,[2.5/3,100-2.5/3])
        minus_seed=(dif.sum()-dif)/15
        minus_page=ratio(values.sum(axis=2,keepdims=True)-values)
        mp=(minus_page[0]-minus_page[1]).mean(0)
        same=[q for q in acc['ledger'] if q['panel']=='fresh' and q['round']==r and q['arm']=='quota'][0]
        distribution=[q for q in acc['acquired'] if int(q['round'])==r and q['arm']=='quota'][0]
        rec.append([r,16,48,int((dif>0).sum()),dif.mean(),base['low'],base['high'],low,high,minus_seed.min(),minus_seed.max(),mp.min(),mp.max(),distribution['letters'],same['corrected'],same['regressed']])
        print(r,*[round(v,4) for v in rec[-1][4:]],flush=True)
    save('独立确认_三轮稳健性.csv',['轮次','配对种子数','测试页数','自主反馈胜出','F1差值_百分点','预设95%下限','预设95%上限','三轮Bonferroni下限','三轮Bonferroni上限','删一对种子后最小均差','删一对种子后最大均差','删一张测试页后最小均差','删一张测试页后最大均差','反馈组每轮新增含字母页均值','反馈组本轮修复数均值','反馈组本轮退化数均值'],rec)
if __name__=='__main__':run()
