"""Matched replications of the legacy mixed worksheet task. No test scoring in training."""
from pathlib import Path
import os,sys,tempfile,random,time,shutil,gc,json,hashlib
D=Path(__file__).resolve().parent
W=D.parent;sys.path.insert(0,str(W/'code'))
import trial as t
assert t.sha(t.__file__)=='18cb3f8e20f1bf21bd9e89d4e24a6de4b79ad1943dccf937bf029a4b1b13541e'
R=D/'repeat';R.mkdir(exist_ok=True)
plan=R/'plan.json'
seeds=[41611,41617,41621,41627,41633,41641,41647,41651]
def protocol():
    return dict(task='original 768 mixed sheets, frozen R0, 30 + 3x30. Reused holdout, same recipe as a100-v1.',seeds=seeds,
      code=t.sha(__file__),base=t.sha(t.__file__),init=t.LOCK,manifest=t.sha(W/'base/public_page_manifest.json'),
      training='seed+round for random sampling, tie breaking and YOLO26n + PP-OCRv5 training. Previous detector is validation selected, OCR fixed final. 80 epochs YOLO (8/page batch), 10 OCR epochs (16/crop batch). No change of budget between arms.',
      primary='R3 feedback minus random micro F1 in percentage points. Show all 3 rounds; 10000 paired seed and page stratified bootstrap draws. No dropping seeds.',
      stability='For a positive claim in this domain require positive R3 gap in >=80 percent of seeds and 95% paired interval lower > 0. All rounds stable additionally requires every round to pass. No pooled claim for a different domain.')
def run(idx,arm):
    import torch
    torch.cuda.set_per_process_memory_fraction(.12,0)
    assert t.get(plan)==protocol() and arm in ['random','feedback']
    seed=seeds[idx];t.PAGE_SEED=seed-100
    root=R/str(seed)/arm;root.mkdir(parents=True,exist_ok=True)
    t.OUT=root;t.MODE=arm
    # Per-job work area, keep audit artifacts and final weights separate.
    t.TEMP=root/'work';t.TEMP.mkdir(exist_ok=True)
    assert os.environ['CUDA_VISIBLE_DEVICES'] in '4567'
    t.write(root/'protocol.json',dict(script=t.sha(t.__file__),preregistered=t.sha(plan),index=idx,arm=arm))
    original=t.train
    def temptrain(*args,**kw):
        folder=t.TEMP
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            try:
                t.TEMP=Path(tmp)
                return original(*args,**kw)
            finally:t.TEMP=folder
    t.train=temptrain
    t.train_arm(arm)
    print('LOCK',seed,arm,t.sha(root/(arm+'_lock.json')),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        assert not plan.exists()
        t.write(plan,protocol())
        print('plan',t.sha(plan))
    else:run(int(sys.argv[1]),sys.argv[2])
