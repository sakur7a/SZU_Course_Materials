"""Sample physical GPUs for child processes of pages_v2 guards. No access to unrelated jobs."""
import os,time,sys,subprocess as sp,signal,json
from pathlib import Path
A=Path(__file__).resolve().parent;D=A.parents[1]
def query(kind,fields):
    rows=sp.check_output(['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,nounits,noheader'],text=True,timeout=15)
    return [r.split(', ') for r in rows.splitlines() if r.strip()]
def main():
    mapping={uid:int(i) for i,uid in query('gpu','index,uuid')}
    last={};empty=0
    while not (A/'audit.stop').exists():
        try:
            guards={}
            for g in range(4,8):
                info=sp.check_output(['ps','-u',str(os.getuid()),'-o','pid=,args='],text=True)
                for line in info.splitlines():
                    pid,cmd=line.strip().split(' ',1)
                    if not cmd.strip().startswith(f'python -u guard.py {g} '):continue
                    q=Path('/proc')/pid
                    if (q/'cwd').resolve()!=D:continue
                    children=(q/'task'/pid/'children').read_text().split()
                    for child in children:guards[int(child)]=(g,int(pid))
            empty=0 if guards else empty+1
            if empty>900:break
            for uid,pid,mem in query('compute-apps','gpu_uuid,pid,used_gpu_memory'):
                try:group=os.getpgid(int(pid))
                except ProcessLookupError:continue
                if group not in guards:continue
                g,owner=guards[group];act=mapping[uid]
                key=(g,group,int(pid));before=last.get(key,(-1,0))
                if act!=g or int(mem)>before[0]+180 or time.time()-before[1]>65:
                    print(json.dumps(dict(ts=time.time(),pid=int(pid),group=group,expected=g,actual=act,MiB=int(mem))),flush=True)
                    last[key]=(max(before[0],int(mem)),time.time())
                if act!=g:
                    os.kill(owner,signal.SIGTERM);raise SystemExit('physical GPU mismatch')
        except (OSError,ValueError,sp.SubprocessError):pass
        time.sleep(2)
if __name__=='__main__':main()
