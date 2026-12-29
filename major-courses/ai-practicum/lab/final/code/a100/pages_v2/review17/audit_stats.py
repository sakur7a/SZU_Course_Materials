"""Post hoc review. Read immutable per-page predictions and verify provenance before inference.
Run from a100/pages_v2/review17. numpy 1.26.4. No remote data needed."""
from pathlib import Path
import sys,os,json,math,copy,random
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
from scorelib import *
from sampling import layout,SEEDS,ARMS
S=A/'metrics';S.mkdir(exist_ok=True)
C=A/'controls'
v=read(D/'reserve/manifest.json');m=read(D/'manifest.json');orig=read(D.parent/'results/a100-v1/public_page_manifest.json')
assert len(v)==48 and Counter((p['topic'],p['style']) for p in v)=={(k,i):12 for k in ['letter','arith'] for i in [0,1]}
def check_partition():
    from collections import Counter
    def rows(pages):return [q for p in pages for q in p['blocks']]
    def hashes(blocks,k):return set(x[k] for x in blocks)
    new=[p for batch in m.values() for p in batch]+v
    old=[p for b in orig.values() for p in b]
    newlabels=rows(new)
    for key in ['id','group','pixel','source_sha256']:assert len(hashes(newlabels,key))==3104
    for key in ['id','source_sha256']:assert not (hashes(newlabels,key)&hashes(rows(old),key))
    assert not hashes(newlabels,'group')&{norm(x['label']).casefold() for x in rows(old)}
    assert len({p['sha256'] for p in new})==388
    assert not {p['sha256'] for p in new}&{p['sha256'] for p in old}
    for j in [1,2,3]:
        assert Counter((p['topic'],p['style']) for p in m['pool'+str(j)])=={(k,i):n for k,n in [('letter',5),('arith',20)] for i in [0,1]}
    sets=[sum((orig[k] for k in ['cold','pool1','pool2','pool3']),[]),orig['val'],orig['test']]
    for i in range(3):
        for j in range(i):
            for k in ('id','source_sha256','label'):
                assert not hashes(rows(sets[i]),k)&hashes(rows(sets[j]),k)
    # page IDs and source image hashes for incremental deployments
    if (A/'system/live_input.json').exists():
        newreal=read(A/'system/live_input.json')['pages']
        used={p['sha256'] for p in v+m['val']+m['test']}
        assert not {p['key'] for p in newreal}&used and len(newreal)==48
        extra=read(A/'system/additional.json')
        for k in ['id','group','pixel','source_sha256']:assert not hashes(rows(extra),k)&hashes(newlabels,k)
        candidates={p['sha256']:p for p in m['pool1']+m['pool2']+m['pool3']+extra}
        already=read(D/'confirm/610708/quota/r3-quota_selection.json')['training_pages']
        for p in newreal:
            assert candidates[p['key']]['id'] not in already
            assert p['blocks']==[dict(box=b['box'],label=b['label']) for b in candidates[p['key']]['blocks']]
    print('Verified partitions and page identity')
def controls():
    cfg=read(C/'plan.json');seal=read(C/'sealed.json')
    assert seal['plan']==sha(C/'plan.json') and cfg['source']==sha(D/'confirm/plan.json') and cfg['original']==sha(D/'confirm/sealed.json')
    assert cfg['seeds']==SEEDS and cfg['arms']==ARMS
    for f,h in cfg['versions'].items():
        file=C/f if (C/f).exists() else D/f
        if f=='trial.py':file=D.parent/'server/code'/f
        assert sha(file)==h,(file,sha(file),h)
    devices=[json.loads(line) for line in (C/'audit.log').read_text().splitlines() if line.startswith('{')]
    assert devices and all(p['expected']==p['actual'] in [4,5,6,7] for p in devices)
    print('Device records',len(devices),Counter(p['expected'] for p in devices))
    for z in SEEDS:
        for arm in ARMS:
            key=f'{z}/{arm}';root=C/'runs'/key;ledger=seal['files'][key]
            for f,h in ledger.items():
                if not f.endswith(('.pdparams','.pt')):assert sha(root/f)==h,f
            tree=read(root/(arm+'_lock.json'));prev='cold'
            base=D/'confirm'/str(z)/'quota'
            assert tree['cold']==read(base/'quota_lock.json')['cold']
            assert (root/'yolo_recipe.txt').read_bytes()==(base/'yolo_recipe.txt').read_bytes()
            ids=[p['id'] for p in orig['cold']]
            for r in (1,2,3):
                k=f'r{r}-{arm}';md=tree[k]
                assert md==read(root/(k+'_done.json'))
                for part in ['ocr','det']:
                    assert md[part]['initialization_sha256' if part=='ocr' else 'init_sha256']==tree[prev][part]['sha256']
                assert md['det']['sha256']==ledger[f'page_models/{k}/detector.pt'] and md['ocr']['sha256']==ledger[f'runs/{k}/final.pdparams']
                obs=read(root/(k+'_pool.json'));pool=m['pool'+str(r)]
                for p,x in zip(pool,obs,strict=True):tally(p,x)
                picked,decisions=layout({q['id']:q for q in pool},obs,arm,z,r)
                sel=read(root/(k+'_selection.json'));ids+=picked
                assert sel['decisions']==decisions and ids==sel['training_pages'] and len(set(ids))==30+6*r
                pred=C/'pred'/str(z)/k
                sr=read(pred/'receipt.json')
                assert sr['result']==sha(pred/'test.json') and sr['seal']==sha(C/'sealed.json') and sr['time']>=seal['time']
                assert sr['model']['det_sha256']==md['det']['sha256'] and sr['model']['ocr_sha256']==md['ocr']['sha256'] and sr['model']['threshold']==md['det']['threshold']
                prev=k
def modelset(tag,arm,r):
    return (C/'runs' if tag=='new' else D/tag),f'r{r}-{arm}'
def budgets(extra):
    import yaml
    s=[];counts={};configs=set()
    for tag,arms in [('shift',['random','feedback','matched']),('confirm',['random','quota','prior'])]+([('new',ARMS)] if extra else []):
        for arm in arms:
            for z in (SEEDS if tag!='shift' else read(D/'shift/plan.json')['seeds']):
                for r in (1,2,3):
                    p,k=modelset(tag,arm,r);root=p/str(z)/arm;sel=read(root/(k+'_selection.json'))
                    src={v['id']:v for v in m['pool'+str(r)]}
                    initial=read(root/(k+'_pool.json'));reports={o['id']:o for o in initial}
                    items=[src[q] for q in sel['added']];M=[reports[q] for q in sel['added']]
                    assert len(items)==6 and len({o['id'] for o in items})==6
                    assert all(o['gt']==8 for o in M)
                    D1=root/'runs'/k
                    rows=(D1/'Train.txt').read_text(encoding='utf8').splitlines()
                    assert len(rows)==240+48*r
                    ix={p['id']:p for p in orig['cold']+m['pool1']+m['pool2']+m['pool3']}
                    labels={f"{i}-{j:03d}":q['label'] for i in sel['training_pages'] for j,q in enumerate(ix[i]['blocks'])}
                    assert {Path(x.split('\t')[0]).stem:x.split('\t')[1] for x in rows}==labels
                    assert len((root/'page_models'/k/'detector_train.csv').read_text().splitlines())==17
                    cfg=yaml.safe_load((D1/'training.yml').read_bytes())
                    g=cfg['Global'];assert g['seed']==z+r and g['epoch_num']==6
                    assert cfg['Train']['loader']['batch_size_per_card']==16 and abs(cfg['Optimizer']['lr']['learning_rate']-3e-5)<1e-10
                    for name in ('seed','save_model_dir','pretrained_model','eval_batch_step','character_dict_path'):g.pop(name,None)
                    for x in ['Train','Eval']:cfg[x]['dataset'].pop('label_file_list')
                    configs.add(dig(cfg))
                    assert max(int(a) for a in re.findall(r'global_step: (\d+)',(D1/'train.log').read_text(encoding='utf8',errors='ignore')))==90+18*r
                    def errors(x):return sum(x[k] for k in ('wrong','miss','extra'))
                    hits=sum(errors(o) for o in initial);seen=sum(sum(a['observed'].values()) for a in sel.get('decisions',[]) if 'observed' in a)
                    letters=sum(p['topic']=='letter' for p in items)
                    s.append(dict(group=tag,arm=arm,seed=z,round=r,letters=letters,chars=sum(len(b['label']) for p in items for b in p['blocks']),wrong=sum(o['wrong'] for o in M),miss=sum(o['miss'] for o in M),extra=sum(o['extra'] for o in M),corrections=sum(errors(o) for o in M),pool_errors=hits,sparse_observed=seen,steps=90+18*r,selected=' '.join(sel['added'])))
    assert len(configs)==1
    print('unique normalized OCR configs',len(configs))
    csvout(S/'budget_by_seed.csv',s)
    for key in dict.fromkeys((x['group'],x['arm']) for x in s):
        current=[x for x in s if (x['group'],x['arm'])==key];n=len(current)//3
        counts['-'.join(key)]={k:sum(x[k] for x in current)/n for k in ['letters','chars','corrections','pool_errors','sparse_observed']}
    write(S/'budget.json',counts)
    for k,x in counts.items():print(k,{p:round(d,2) for p,d in x.items()})
    pmf=np.array([math.comb(5,j)*math.comb(20,3-j)/math.comb(25,3) for j in range(4)])
    dist=np.array([1.])
    for i in range(96):dist=np.convolve(dist,pmf)
    csvout(S/'randomization.csv',[dict(total=j,probability=x) for j,x in enumerate(dist)])
    print('P[total<=41]',dist[:42].sum())
if __name__=='__main__':
 check_partition()
 if '--new' in sys.argv:controls()
 budgets('--new' in sys.argv)
