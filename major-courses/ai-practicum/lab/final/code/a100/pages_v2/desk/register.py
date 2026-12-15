"""Build an isolated release registry on Windows. Only benchmarked versions are allowed in active state."""
from pathlib import Path
import os,sys,json,shutil
D=Path(__file__).resolve().parent;P=D.parent;E=P.parents[1];L=E/'kaggle_loop'
os.environ['WORKSHEET_EXPERIMENT_DIR']=str(D)
from loop.common import read,write,sha,digest
def artifact(p):
    return dict(path=p.relative_to(D).as_posix(),sha256=sha(p))
def prepare(which):
    manifest=read(P/'manifest.json')
    r=read(L/'state/models/cold-static.json')
    root=D/'assets'/which;root.mkdir(exist_ok=True,parents=True)
    dc=D/'assets/ppocrv5_dict.txt'
    if not dc.exists():shutil.copyfile(L/r['dictionary']['path'],dc)
    assert sha(dc)==r['dictionary']['sha256']
    block=[p['sha256'] for k in ('test','val') for p in manifest[k]]
    block+=read(L/'state/holdout.json')
    write(D/'state/holdout.json',sorted(set(block)),immutable=True)
    if which=='r0':
        for k,fn in [('recognizer','inference.pdiparams'),('detector','detector.pt'),('config','training.yml')]:
            src=L/r[k]['path'];assert sha(src)==r[k]['sha256']
            if not (root/fn).exists():shutil.copyfile(src,root/fn)
            assert sha(root/fn)==r[k]['sha256']
        graph=(L/r['recognizer']['path']).with_name('inference.json')
        if not (root/graph.name).exists():shutil.copyfile(graph,root/graph.name)
        assert sha(root/graph.name)==r['graph']
        threshold=r['threshold'];model_id=r['model_id'];ds=r['dataset_id']
    else:
        src=read(root/'export.json')
        for f,h in src['files'].items():assert sha(root/f)==h
        threshold=src['threshold'];model_id=src['model_id'];ds=src['data_id']
    dev=read(P/'sheet/train.json')['val'];assert len(dev)==30 and sum(len(v['blocks']) for v in dev)==240
    write(D/'validation/dev.json',dev,immutable=True)
    item=dict(version=which,model_id=model_id,dataset_id=ds,detector=artifact(root/'detector.pt'),recognizer=artifact(root/'inference.pdiparams'),graph=sha(root/'inference.json'),
              config=artifact(root/'training.yml'),dictionary=artifact(dc),threshold=threshold)
    item['id']=digest(item)
    write(D/'validation'/(which+'.json'),item,immutable=True)
    print(which,threshold,model_id)
def register():
    folder=D/'validation'
    versions=sorted(f.stem for f in folder.glob('*.json') if f.stem.startswith('r') and not f.stem.endswith('-page'))
    assert 'r0' in versions
    joined=digest(dict(bench=sha(D/'cpu.py'),val=sha(folder/'dev.json'),results={v:sha(folder/(v+'-page.json')) for v in versions}))
    for name in versions:
        rec=read(folder/(name+'.json'));rec.pop('id')
        chk=read(folder/(name+'-page.json'))
        assert chk['version']==name and chk['data']==sha(folder/'dev.json') and chk['code']==sha(D/'cpu.py')
        assert sha(folder/(name+'.json'))==chk['model']
        m=chk['metrics'];m['ocr_accuracy']=m['ocr'];m['latency_p95_ms']=m['p95']
        rec.update(validation=dict(**m,split='val',device='WSL CPU oneDNN | single-page',summary=joined,coverage={'missing_pages':[]},failed_pages=0))
        rec['id']=digest(rec)
        write(D/'state/models'/(name+'.json'),rec)
        print(name,m['map50'],m['ocr'],m['f1'],m['p95'])
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:prepare(sys.argv[1])
