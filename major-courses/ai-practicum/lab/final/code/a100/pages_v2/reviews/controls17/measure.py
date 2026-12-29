"""No further tuning. Evaluate all sealed checkpoints on the same 48 pages, only IDs and hashes here."""
from pathlib import Path
import sys,os,inspect,time
A=Path(__file__).resolve().parent;D=A.parents[1];R=A/'runs'
sys.path.insert(0,str(A))
from study import *
def run(gpu):
    import torch
    torch.cuda.set_per_process_memory_fraction(.10,0)
    t.hardware()
    assert t.ENV_PY==D/'paddle-bound' and os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    assert plan()==get(A/'plan.json')
    seal=get(A/'sealed.json')
    assert seal['plan']==sha(A/'plan.json')
    assert sha(D/'reserve/ids.json')==get(D/'confirm/plan.json')['reserve']['images']
    def image(p):
        f=D/'sheet/images'/(p['id']+'.jpg')
        assert sha(f)==p['sha256']
        return dict(path=str(f),id=p['id'])
    test=list(map(image,get(D/'reserve/ids.json')));val=list(map(image,get(D/'sheet/train.json')['val'][:6]))
    t.TEMP=A/f'score-{gpu}';t.TEMP.mkdir(exist_ok=True)
    src=inspect.getsource(t.measure)
    assert src.count('for split in ("val","test"):')==1
    ns=dict(vars(t));ns.update(page_counts=lambda *a:{},metrics=lambda *a:{},record=lambda *a,**kw:None)
    exec(compile(src.replace('for split in ("val","test"):','for split in ("test",):'),'frozen','exec'),ns)
    for i in range(gpu-4,16,4):
        z=SEEDS[i]
        ns['OUT']=A/'pred'/str(z)
        for arm in ARMS:
            root=R/str(z)/arm
            model_file=root/(arm+'_lock.json')
            assert sha(model_file)==seal['files'][str(z)+'/'+arm][model_file.name]
            for n in [3,1,2]:
                k=f'r{n}-{arm}';m=get(model_file)[k]
                output=ns['OUT']/k;receipt=output/'receipt.json'
                if receipt.exists():
                    x=get(receipt);assert x['seal']==sha(A/'sealed.json') and x['result']==sha(output/'test.json');continue
                report=ns['measure'](k,m,root,dict(test=test,val=val))
                write(receipt,dict(seal=sha(A/'sealed.json'),result=sha(output/'test.json'),model=report,time=time.time(),gpu=gpu))
                print('SCORED',z,k,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
