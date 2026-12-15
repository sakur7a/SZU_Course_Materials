"""Verify all model archives and collect portable artifacts, never camera inputs or account credentials."""
from pathlib import Path
import json,time,tarfile,hashlib,sys,re
D=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def get(p):return json.loads(p.read_bytes())
def main(tag):
    root=D/tag;part=[root/'sealed.json',root/'plan.json']
    seal=get(root/'sealed.json');sig=sha(root/'sealed.json');plan=get(root/'plan.json')
    arr=list((root/'pred').glob('*/*/receipt.json'))
    assert len(arr)==1+3*len(seal['files'])
    for path in arr:
        rec=get(path);assert rec['lock']==sig and rec['time']>seal['time']
        for k,h in rec['outputs'].items():assert sha(path.parent/k)==h;part.append(path.parent/k)
        part.append(path)
    for item,record in seal['files'].items():
        for src,h in record.items():
            p=root/item/src
            assert p.is_file()
            if p.suffix not in ('.pt','.pdparams'):
                assert sha(p)==h
                part.append(p)
        part.extend((root/item).glob('*machine*.json'))
        if (root/item/'yolo_recipe.txt').exists():part.append(root/item/'yolo_recipe.txt')
    for p in root.glob('*.log'):
        if len(p.name)<60:part.append(p)
    audit=[json.loads(x) for x in (D/'gpu_audit.log').read_text().splitlines() if x.startswith('{')]
    assert all(r['expected']==r['actual'] and 4<=r['actual']<=7 for r in audit)
    (root/'gpu.json').write_text(json.dumps(audit,indent=1));part.append(root/'gpu.json')
    cp=root/'receipt.json'
    cp.write_text(json.dumps(dict(outputs={f.relative_to(root).as_posix():sha(f) for f in part},created=time.time(),lock=sig),indent=1))
    part.append(cp)
    dst=D/(tag+'.tgz')
    with tarfile.open(dst,'w:gz',compresslevel=3) as tar:
        for p in sorted(set(part)):tar.add(p,arcname=p.relative_to(D).as_posix())
    print(tag,'models',len(arr),'files',len(part),'bytes',dst.stat().st_size,sha(dst))
if __name__=='__main__':main(sys.argv[1])
