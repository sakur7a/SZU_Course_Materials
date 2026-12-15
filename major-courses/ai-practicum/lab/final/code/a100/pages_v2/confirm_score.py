"""Fresh panel and earlier stress test analyzed separately. Never pool the two panels."""
from verify import *
from analyze import aggregate
def report():
    data,plan,models=audit('confirm');root=D/'confirm';seeds=plan['seeds'];arms=plan['arms']
    assert seeds==[610001+101*i for i in range(16)] and arms==['random','quota','prior']
    table=[];pairs=[];paired=[];perpage=[]
    previous=read(D/'shift/summary.json')
    for panel,sl in [('fresh',slice(None,48)),('old',slice(48,None))]:
        pages=data['test'][sl]
        def eval_model(z,k):
            name='cold/cold' if k=='cold' else str(z)+'/'+k
            f=root/'pred'/name
            raw=read(f/'receipt.json')['model']
            full=read(f/'test.json')
            assert len(full)==208 and all(u['id']==p['id'] for u,p in zip(full,data['test']))
            m,x,h=metrics(pages,full[sl],raw['threshold'])
            m['mib']=(raw['detector_bytes']+raw['recognizer_bytes'])/1048576
            return m,x,h
        cold,x0,fl0=eval_model(0,'cold')
        table.append(dict(panel=panel,seed=0,arm='cold',round=0,**cold))
        prev={(a,z):(cold,x0,fl0) for a in arms for z in seeds}
        for n in (1,2,3):
            cube=[]
            for arm in arms:
                layer=[]
                for z in seeds:
                    m,x,h=eval_model(z,f'r{n}-{arm}');pr,_,ph=prev[arm,z]
                    table.append(dict(panel=panel,seed=z,arm=arm,round=n,**m,corrected=int((h&~ph).sum()),regressed=int((ph&~h).sum()),
                       delta=(m['f1']-pr['f1'])*100,delta_ap=(m['map50']-pr['map50'])*100,delta_ocr=(m['ocr']-pr['ocr'])*100))
                    prev[arm,z]=(m,x,h);layer.append(x)
                    for pg,stat in zip(pages,x):
                        perpage.append(dict(panel=panel,round=n,arm=arm,seed=z,page=pg['id'],topic=pg['topic'],style=pg['style'],tp=int(stat[0]),pred=int(stat[1]),gt=int(stat[2])))
                cube.append(layer)
            cube=np.asarray(cube)
            for scope in ['all','backlog','arith','letter','style0','style1']:
                val,reps=boot(cube,pages,'confirm',scope)
                for left,right in [('quota','random'),('quota','prior'),('prior','random')]:
                    x=comparison('confirm',n,scope,arms,val,reps,left,right)
                    pairs.append(dict(panel=panel,**x))
                    for j,z in enumerate(seeds):
                        paired.append(dict(panel=panel,scope=scope,round=n,seed=z,left=left,right=right,
                             left_f1=val[arms.index(left),j],right_f1=val[arms.index(right),j],gap=x['seed_differences'][j]))
                    if scope=='all' or n==3 and left=='quota' and right=='random':
                        print(panel,scope,n,left,right,*[round(x[k],3) for k in ['left_f1','right_f1','gap','low','high','wins']],x['stable'])
    q=aggregate([r for r in table if r['round']],['tp','pred','gt','extra','wrong','miss','map50','ocr','f1','p50','p95','mib','delta','delta_ap','delta_ocr','corrected','regressed'],['panel','arm','round'])
    with (root/'choices.csv').open(encoding='utf-8-sig') as f:choices=list(csv.DictReader(f))
    pick=aggregate(choices,['new_pages','letters','new_unique','miss','wrong','extra'],['arm','round'])
    cold=[r for r in table if r['round']==0]
    csvout(root/'byseed.csv',table);csvout(root/'ledger.csv',cold+q);csvout(root/'paired.csv',pairs);csvout(root/'differences.csv',paired)
    csvout(root/'cases.csv',perpage);csvout(root/'acquired.csv',pick)
    write(root/'summary.json',dict(task='confirm',cold=cold,ledger=q,pairs=pairs,acquired=pick))
if __name__=='__main__':report()
