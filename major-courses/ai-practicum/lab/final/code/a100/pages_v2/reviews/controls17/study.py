"""Same frozen setup, fine-tuning, calibration, seed and within-stratum lottery as confirm.py. No test reads."""
from pathlib import Path
import sys,os,inspect,tempfile,shutil,json,time,hashlib
A=Path(__file__).resolve().parent;D=A.parents[1];R=A/'runs'
sys.path[:0]=[str(A),str(D)]
from sampling import SEEDS,ARMS,layout
import confirm as c
t=c.t;write=t.write;get=t.get;sha=t.sha
def plan():
    return dict(source=sha(D/'confirm/plan.json'),original=sha(D/'confirm/sealed.json'),
      seeds=SEEDS,arms=ARMS,purpose='Exploratory post hoc, no change to original primary comparison. Same candidates and validation; reusing the 48 test pages after all new models are sealed. No checkpoint selection on test.',
      alternatives=['Second uniform draw using the same shuffled order as quota before topic filtering.','Proportion: 58 of 288 added pages letter, preassigned by seed and round.','Sparse: retain each true error independently with probability .25; own parent updates each round. Missing pages receive zero errors, ties broken uniformly.'],
      comparisons=['R3 full feedback minus second lottery','R3 full feedback minus proportional control','R3 sparse minus second lottery','R3 sparse minus full','R3 full minus average of both uniform draws, not independent replicates','R3 full minus fixed 3+3, originally run'],
      secondary='R1/R2 exploratory trajectories; 4:1 test reweighting; report all. Shared seed/page bootstrap, no change to deployment.',
      versions={p.name:sha(p) for p in [Path(t.__file__),D/'confirm.py',D/'bound.py',D/'paddle-bound',D/'guard.py',A/'study.py',A/'sampling.py',A/'measure.py',A/'lock.py',A/'run.sh']})
def check():
    assert sha(D/'confirm/plan.json')=='6a3be85e7baa1f4c47b1cab273eea47604549b0b9aa1ca94ef257f810bf44bfc'
    assert sha(D/'confirm/sealed.json')=='d9a9035dd5fdd30e54d2227101e7eb7e5d2fe93982ea9b1409b4017eda820957'
    assert c.spec()==get(D/'confirm/plan.json')
def prepare():
    check();A.joinpath('runs').mkdir(exist_ok=True)
    assert not (A/'plan.json').exists()
    assert shutil.disk_usage('/tmp').free>55*1024**3 and shutil.disk_usage(D).free>28*1024**3
    scratch=Path(tempfile.mkdtemp(prefix='wjz_dec17_',dir='/dev/shm'))
    inter=Path(tempfile.mkdtemp(prefix='wjz_dec17_',dir='/tmp'))
    write(A/'locations.json',dict(scratch=str(scratch),intermediate=str(inter)))
    for z in SEEDS:
        for arm in ARMS:
            root=R/str(z)/arm
            area=scratch/str(z)/arm;area.mkdir(parents=True)
            root.mkdir(parents=True)
            (root/'work').symlink_to(area,target_is_directory=True)
            for r in (1,2):
                x=inter/str(z)/arm/f'r{r}-{arm}';x.mkdir(parents=True)
                p=root/'runs'/x.name;p.parent.mkdir(exist_ok=True)
                p.symlink_to(x,target_is_directory=True)
    write(A/'plan.json',plan())
    print('LOCK PLAN',sha(A/'plan.json'))
def fit(i,arm):
    check();assert plan()==get(A/'plan.json') and arm in ARMS
    snippet=inspect.getsource(c.main)
    assert snippet.count("if arm=='quota'")==1
    snippet=snippet.replace("if arm=='quota'","if arm=='sparse'").replace("get(R/'plan.json')==spec()","get(A/'plan.json')==plan()")
    ns=dict(vars(c),layout=layout,ARMS=ARMS,SEEDS=SEEDS,A=A,R=R,plan=plan)
    exec(compile(snippet,'same_recipe','exec'),ns)
    ns['main'](i,arm)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:fit(int(sys.argv[1]),sys.argv[2])
