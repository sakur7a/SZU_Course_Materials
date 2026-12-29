from study import *
from pathlib import Path
import tarfile
seal=get(A/'sealed.json')
with tarfile.open(A/'results.tgz','w:gz',compresslevel=3) as z:
 def add(p):z.add(p,arcname=str(p.relative_to(A)))
 for p in [A/f for f in ['plan.json','sealed.json','audit.log']]+list(A.glob('*.py'))+list(A.glob('*.sh'))+list(A.glob('score-*.log')):add(p)
 for key,items in seal['files'].items():
    root=R/key
    for f,h in items.items():
        if not f.endswith(('.pdparams','.pt')):
            assert sha(root/f)==h
            add(root/f)
    add(root/'machine.json');add(root/'yolo_recipe.txt')
    sd,arm=key.split('/')
    for n in range(1,4):
        p=A/'pred'/sd/f'r{n}-{arm}'
        rec=get(p/'receipt.json')
        assert rec['time']>=seal['time'] and rec['seal']==sha(A/'sealed.json') and rec['result']==sha(p/'test.json')
        add(p/'receipt.json');add(p/'test.json')
print('FINISHED',sha(A/'results.tgz'))
