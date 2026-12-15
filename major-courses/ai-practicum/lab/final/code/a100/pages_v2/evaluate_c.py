"""Single-page paired measurements. The worker sees no gold page regions or transcripts at inference."""
import sys,os,time,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;W=D.parent
sys.path.insert(0,str(W/'code'))
import trial as t
from trial import get,sha,write
from seal_c import chain
import numpy as np,torch
def measure(tag,worker,total):
    R=D/tag
    assert tag in ('confirm',)
    torch.cuda.set_per_process_memory_fraction(.10,0)
    t.hardware()
    t.MODE=('random','feedback')[worker%2]  # separate progress paths; avoid shared-file writes
    sealed=get(R/'sealed.json')
    assert sealed['plan']==sha(R/'plan.json') and sealed['evaluation']==sha(D/'evaluate.py')
    if tag=='confirm':
        assert sha(D/'sheet/test_ids.json')==get(R/'plan.json')['freeze']['test']
        assert sha(D/'reserve/ids.json')==get(R/'plan.json')['reserve']['images']
        test=get(D/'reserve/ids.json')+get(D/'sheet/test_ids.json');val=get(D/'sheet/train.json')['val']
        source=D/'sheet/images'
    else:
        data=get(W/'base/public_page_manifest.json')
        test=data['test'];val=data['val'];source=W/'data/pages/images'
    def without_truth(p):
        f=source/(p['id']+'.jpg');assert sha(f)==p['sha256']
        return dict(id=p['id'],path=str(f))
    splits={'test':list(map(without_truth,test)),'val':list(map(without_truth,val))}
    t.page_counts=lambda page,pred:{}
    t.metrics=lambda rows,pages:dict(p50_ms=float(np.percentile([v['ms'] for v in rows],50)),p95_ms=float(np.percentile([v['ms'] for v in rows],95)))
    assert t.ENV_PY==D/'paddle-bound'
    tasks=[('cold','cold',t.init_model(),t.INITIAL)]
    for i,(z,arm,root) in enumerate(chain(R)):
        lk=root/(arm+'_lock.json')
        assert sha(lk)==sealed['files'][root.relative_to(R).as_posix()][lk.name]
        for n,m in get(lk).items():
            if n!='cold':tasks.append((str(z),n,m,root))
    t.TEMP=R/f'tmp-score-{worker}';t.TEMP.mkdir(exist_ok=True)
    for seed,name,m,root in tasks[worker::total]:
        t.OUT=R/'pred'/seed;t.OUT.mkdir(exist_ok=True,parents=True)
        t.record=lambda stage,**details:print(stage,details.get('model'),details.get('split'),flush=True)
        path=t.OUT/name
        if (path/'receipt.json').exists():
            prev=get(path/'receipt.json')
            assert prev['lock']==sha(R/'sealed.json') and all(sha(path/f)==v for f,v in prev['outputs'].items())
            continue
        assert os.environ['WORKSHEET_GPU']==os.environ['CUDA_VISIBLE_DEVICES']
        rec=t.measure(name,m,root,splits)
        write(path/'receipt.json',dict(lock=sha(R/'sealed.json'),model=rec,outputs={k+'.json':sha(path/(k+'.json')) for k in splits},time=time.time(),gpu=os.environ['WORKSHEET_GPU']))
        print('SCORED',seed,name,time.ctime(),flush=True)
    print('COMPLETED',tag,worker,total,flush=True)
if __name__=='__main__':measure(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
