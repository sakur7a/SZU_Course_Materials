"""Use private temporary memory only for future per-job scratch; verified models remain on the project volume.
Only this script's own newly created symlinks/temporary files can be retired.
"""
from pathlib import Path
import os,sys,tempfile,json,shutil,hashlib,time
D=Path(__file__).resolve().parent
stamp=D/'scratch_c.json'
def free():
    available=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])*1024
    return min(available,shutil.disk_usage('/dev/shm').free)
def map_new():
    assert not stamp.exists() and free()>100*1024**3
    temp=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='wjz-worksheets-'))
    targets=[]
    for study in ('confirm',):
        plan=json.loads((D/study/'plan.json').read_bytes())
        for s in plan['seeds']:
            for arm in plan.get('arms',['random','feedback']):
                p=D/study/str(s)/arm/'work'
                assert not p.exists() and not p.is_symlink()
                targets.append(p.relative_to(D).as_posix())
    stamp.write_text(json.dumps(dict(root=str(temp),targets=targets,free_gib=free()/2**30,time=time.time()),indent=1))
    for v in targets:
        q=temp/v;p=D/v;q.mkdir(parents=True,mode=0o700)
        p.parent.mkdir(exist_ok=True,parents=True);p.symlink_to(q,target_is_directory=True)
    print(len(targets),temp)
def content(path):
    paths=list(path.rglob('*'))
    assert all(not p.is_symlink() for p in paths)
    return {p.relative_to(path).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
def restore():
    record=json.loads(stamp.read_bytes());base=Path(record['root'])
    assert base.parent==Path('/dev/shm') and base.name.startswith('wjz-worksheets-') and base.resolve()==base and base.owner()==D.owner()
    done=0
    for v in record['targets']:
        p=D/v;q=base/v
        if not p.is_symlink():continue
        if not (p.parent/(p.parent.name+'_lock.json')).exists():continue
        assert p.parent.is_relative_to(D) and p.parent.resolve()==p.parent and p.name=='work'
        assert p.resolve()==q and q.is_relative_to(base) and q.resolve()==q
        tmp=p.with_name('scratch-copy')
        assert not tmp.exists()
        shutil.copytree(q,tmp)
        assert content(tmp)==content(q) and p.is_symlink() and p.resolve()==q
        p.unlink();tmp.rename(p)
        assert p.is_dir() and not p.is_symlink() and content(p)==content(q)
        shutil.rmtree(q);done+=1
    print('restored',done,'remaining',sum((D/v).is_symlink() for v in record['targets']))
    if not any((D/v).is_symlink() for v in record['targets']):
        for p in sorted(base.rglob('*'),key=lambda p:-len(p.parts)):p.rmdir()
        base.rmdir()
        (D/'scratch_c-restored.json').write_text(json.dumps(dict(count=len(record['targets']),time=time.time())))
if __name__=='__main__':
    if sys.argv[1]=='map':map_new()
    elif sys.argv[1]=='restore':restore()
