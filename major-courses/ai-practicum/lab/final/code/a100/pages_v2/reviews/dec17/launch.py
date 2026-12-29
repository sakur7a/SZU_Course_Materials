"""Single physical GPU 0 only. Run in a private job folder. Observe only our process group."""
import subprocess as sp,os,sys,signal,time,fcntl,json,shutil
from pathlib import Path
A=Path(__file__).resolve().parent
D=A.parents[1]
os.chdir(D)
def report(stage,pct,msg,**kw):
    print('@@'+json.dumps(dict(stage=stage,percent=pct,message=msg,**kw)),flush=True)
def gpu():
    card,uid,avail=sp.check_output(['nvidia-smi','-i','0','--query-gpu=name,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12).strip().split(', ')
    if 'A100' not in card:raise RuntimeError(card)
    return uid,int(avail)
def main():
    lock=(D/'gpu0.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    uid,free=gpu()
    if shutil.disk_usage(D).free<12*1024**3:raise ValueError('disk headroom')
    for _ in range(90):
        if free>=16000:break
        report('waiting',9,'GPU 0 等待显存余量',free=free);time.sleep(10);_,free=gpu()
    else:raise TimeoutError('GPU 0 busy')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',WORKSHEET_GPU='0',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',FLAGS_allocator_strategy='auto_growth',NO_ALBUMENTATIONS_UPDATE='1',WANDB_MODE='disabled',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2',YOLO_OFFLINE='True')
    wrapper=A/'paddle-live'
    wrapper.write_text('#!/bin/bash\nset -eu\nexport CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID\nexec "$WORK/paddle-python" "$@"\n')
    wrapper.chmod(0o700)
    low=free;peak=0;count=0;start=time.time()
    def stop(*args):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=12)
            except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        if args:raise SystemExit(143)
    for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    for command in [[sys.executable,'-u',str(A/'frozen_eval.py')]]:
        p=sp.Popen(command,env=env,start_new_session=True)
        try:
            while p.poll() is None:
                device,free=gpu();low=min(low,free)
                if device!=uid or free<5400 or time.time()-start>3600:raise RuntimeError('GPU guard stopped this job')
                records=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=12)
                used=0
                for row in records.splitlines():
                    dev,pid,mem=row.split(', ')
                    try:group=os.getpgid(int(pid))
                    except ProcessLookupError:continue
                    if group!=p.pid:continue
                    if dev!=uid:raise RuntimeError('wrong physical card')
                    count+=1;used+=int(mem)
                    with (A/'audit.jsonl').open('a') as h:h.write(json.dumps([time.time(),dev,pid,int(mem),free])+'\n')
                peak=max(peak,used)
                if used>11000:raise RuntimeError('GPU job exceeded 11 GiB guard')
                try:p.wait(timeout=2)
                except sp.TimeoutExpired:pass
        finally:stop()
        if p.returncode:raise RuntimeError('remote stage failed '+str(p.returncode))
        if (A/'rejected').exists():break
    if not count:raise RuntimeError('no device samples')
    report('review',74,'A100 验证完成',gpu=0,uuid=uid,observations=count,peak=peak,minimum_free=low)
if __name__=='__main__':main()
