"""Prospective within an explicitly post-hoc audit. No test inputs."""
import random
SEEDS=[610001+101*j for j in range(16)]
ARMS=['lottery','proportion','sparse']
def layout(ids,rows,arm,seed,r):
    assert arm in ARMS
    i=SEEDS.index(seed)
    rnd=random.Random(seed+1000*r)
    perm=random.Random(seed+1000*r+90000)
    thinning=random.Random(f'20261217:report:{seed}:{r}')
    picks=[];decisions=[]
    for j in [0,1]:
        rows_j=sorted([v for v in rows if v['style']==j],key=lambda v:v['id'])
        lot=[v['id'] for v in rows_j];assert len(lot)==25
        perm.shuffle(lot)
        if arm=='lottery':
            picks+=lot[:3];continue
        if arm=='proportion':
            # Preassigned schedule: 1 letter per round plus 1 extra in one
            # round for 10 of 16 seeds. Neither model nor outcome dependent.
            total=1+int((i*7)%16<10 and r==1+(i%3))
            count=int(j==(i+r)%2 or total==2)
            decisions.append(dict(style=j,letter=count))
        else:
            reports={q['id']:sum(thinning.random()<.25 for _ in range(q['miss']+q['wrong']+q['extra'])) for q in rows_j}
            rnd.shuffle(rows_j)
            heads=[q['id'] for q in sorted(rows_j,key=lambda q:-reports[q['id']])[:3]]
            count=sum(ids[k]['topic']=='letter' for k in heads)
            decisions.append(dict(style=j,letter=count,heads=heads,observed=reports))
        for t,n in [('arith',3-count),('letter',count)]:
            picks.extend([k for k in lot if ids[k]['topic']==t][:n])
    assert len(set(picks))==6
    return sorted(picks),decisions
