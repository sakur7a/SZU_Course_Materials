"""Schedule one owned process group on one explicitly allowed accelerator at a time."""
import os,sys,subprocess as sp,signal,time,fcntl,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D)
gpu=int(sys.argv[1])
assert gpu in (4,5,6,7)
def free():
    name,avail=sp.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=name,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12).strip().split(',')
    assert 'A100' in name
    return int(avail)
def main():
    with (D/f'gpu{gpu}.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        limit=int(os.environ.get('MINIMUM_FREE','7700'))
        assert limit>=5400
        last=time.monotonic()-400
        while free()<limit or shutil.disk_usage(D).free<20*1024**3:
            if time.monotonic()-last>300:
                print('waiting for headroom',gpu,time.ctime(),flush=True);last=time.monotonic()
            time.sleep(25)
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONUNBUFFERED='1',NO_ALBUMENTATIONS_UPDATE='1',WANDB_MODE='disabled',FLAGS_allocator_strategy='auto_growth',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0')
        print('begin',time.ctime(),gpu,free(),sys.argv[2:],flush=True)
        proc=sp.Popen(sys.argv[2:],env=env,start_new_session=True)
        def stop(*a):
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=15)
                except sp.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        signal.signal(signal.SIGTERM,stop)
        low=100000
        try:
            while proc.poll() is None:
                avail=free();low=min(low,avail)
                if avail<1600:
                    print('headroom stop',time.ctime(),gpu,avail,flush=True)
                    stop();return 72
                try:proc.wait(timeout=4)
                except sp.TimeoutExpired:pass
        finally:stop()
        print('finish',time.ctime(),gpu,low,proc.returncode,flush=True)
        return proc.returncode
if __name__=='__main__':sys.exit(main())
