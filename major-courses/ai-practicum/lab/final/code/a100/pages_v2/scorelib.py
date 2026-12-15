"""Independent NumPy evaluator. No YOLO, Paddle, ML environment or external services needed."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,re,io,json,hashlib,itertools
import numpy as np
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
# Original receipts retain the pre-redaction SHA256 identifiers.
# Check each redacted file against its new digest before resolving its original identifier.
_public=json.loads((D/'public_digests.json').read_bytes()) if (D/'public_digests.json').exists() else {}
def sha(p):
    actual=hashlib.sha256(p.read_bytes()).hexdigest()
    if not _public:return actual
    try: name=p.resolve().relative_to(D.parents[1]).as_posix()
    except ValueError:return actual
    if name not in _public:return actual
    record=_public[name]
    if actual!=record['public']:raise ValueError('Public copy modified: '+name)
    return record['original']
def dig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
def csvout(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        tbl=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        tbl.writeheader();tbl.writerows(rows)
def norm(t):
    t=re.sub(r"\\(?:left|right)(?![A-Za-z])","",t)
    for b,a in ((r"\times","*"),(r"\cdot","*"),(r"\div","/")):t=t.replace(b,a)
    return ''.join(t.split()).translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "·": "*", "⋅": "*"}))
def iou(u,v):
    a,b,c,d=u;l,t,r,h=v
    z=max(0,min(c,r)-max(a,l))*max(0,min(d,h)-max(b,t))
    return z/max((c-a)*(d-b)+(r-l)*(h-t)-z,1)
def align(gt,ps):
    left=set(range(len(gt)))
    for item in sorted(ps,key=lambda x:-x['score']):
        j=max(sorted(left),key=lambda k:iou(item['box'],gt[k]['box']),default=None)
        if j is not None and iou(item['box'],gt[j]['box'])>=.5:left.remove(j)
        else:j=None
        yield item,j
def tally(p,r):
    assert p['id']==r['id']
    gt=p['blocks'];flags=np.zeros(len(gt),np.int8);extra=0
    for item,j in align(gt,r['predictions']):
        if j is None:extra+=1
        else:flags[j]=2 if norm(item['prediction'])==gt[j]['label'] else 1
    z=dict(tp=int(sum(flags==2)),wrong=int(sum(flags==1)),miss=int(sum(flags==0)),extra=extra,gt=len(gt),pred=len(r['predictions']))
    assert z['pred']==z['tp']+z['wrong']+z['extra']
    for k,v in z.items():
        if k in r:assert r[k]==v,(k,r[k],v)
    return z,flags==2
def metrics(pages,obs,tau=None):
    pairs=[];rows=[];flags=[]
    for p,r in zip(pages,obs,strict=True):
        if tau is not None:assert [(v['box'],v['score']) for v in r['proposals'] if v['score']>=tau]==[(v['box'],v['score']) for v in r['predictions']]
        stat,fl=tally(p,r);rows.append(stat);flags.extend(fl.tolist())
        pairs.extend((v['score'],int(j is not None)) for v,j in align(p['blocks'],r['proposals']))
    n=np.array([[z[k] for k in ('tp','pred','gt')] for z in rows],float)
    agg={k:sum(z[k] for z in rows) for k in rows[0]}
    hits=np.cumsum([v for _,v in sorted(pairs,key=lambda x:-x[0])])
    precision=hits/np.arange(1,len(hits)+1)
    ap=np.mean([precision[hits*100>=i*agg['gt']].max(initial=0.) for i in range(101)])
    ms=[r['ms'] for r in obs]
    agg.update(map50=float(ap),ocr=agg['tp']/max(1,agg['tp']+agg['wrong']),f1=2*agg['tp']/(agg['pred']+agg['gt']),p50=float(np.median(ms)),p95=float(np.percentile(ms,95)),pages=len(pages))
    return agg,n,np.array(flags)
def ratio(z):
    return 200.*z[...,0]/np.maximum(z[...,1]+z[...,2],1e-12)
def boot(cube,pages,tag,scope):
    """cube: methods x seeds x pages x [exact, proposals, gold]. Crossed bootstrap preserving common samples."""
    k,s,n,c=cube.shape
    assert c==3 and len(pages)==n
    by=defaultdict(list);weight=np.ones(n)
    for i,p in enumerate(pages):
        by[p['style'],p.get('topic',len(p['blocks']))].append(i)
        if scope=='backlog':weight[i]=4 if p['topic']=='arith' else 1
        if scope in ('arith','letter'):weight[i]=int(p['topic']==scope)
        if scope in ['style0','style1']:weight[i]=int(p['style']==int(scope[-1]))
    val=ratio(np.einsum('kspc,p->ksc',cube,weight))
    rng=np.random.default_rng(287550)
    replicates=[]
    mat=cube.transpose(2,0,1,3).reshape(n,-1)
    for _ in range(40):
        sel=rng.integers(s,size=(250,s))
        ix=np.concatenate([rng.choice(v,size=(250,len(v)),replace=True) for v in by.values()],axis=1)
        cnt=np.bincount((ix+np.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n)*weight
        temp=ratio((cnt@mat).reshape(250,k,s,3))
        replicates.append(np.take_along_axis(temp,sel[:,None,:],axis=2).mean(2))
    return val,np.concatenate(replicates)
def comparison(tag,r,scope,names,val,sample,left,right):
    a,b=names.index(left),names.index(right)
    diff=val[a]-val[b];lo,hi=np.percentile(sample[:,a]-sample[:,b],[2.5,97.5])
    signs=np.array(list(itertools.product([-1.,1.],repeat=len(diff))))
    p=np.mean(abs((signs@diff)/len(diff))>=abs(diff.mean())-1e-10)
    good=int((diff>0).sum())
    return dict(task=tag,round=r,scope=scope,left=left,right=right,left_f1=val[a].mean(),right_f1=val[b].mean(),gap=diff.mean(),
        low=lo,high=hi,wins=good,ties=int((diff==0).sum()),n=len(diff),sd=diff.std(ddof=1),min=diff.min(),max=diff.max(),
        p_signflip=p,stable=bool(lo>0 and good/len(diff)>=.8),seed_differences=diff.tolist())
if __name__=='__main__':
    # Replay the prior full-sheet estimates to check that our evaluator implements the same metric.
    f=D.parent/'results/a100-v1'
    test=read(f/'public_page_manifest.json')['test']
    for name,q in read(f/'summary.json').items():
        m,_,_=metrics(test,read(f/name/'test.json'),q['threshold'])
        assert all(abs(m[k]-q['test'][k])<1e-10 for k in ('f1','map50','tp','miss','wrong','extra'))
        assert abs(m['ocr']-q['test']['ocr_accuracy'])<1e-10
        print(name,round(m['f1']*100,4))

