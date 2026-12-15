"""Independently replay acquisition, parent linkage, stratification, train files and scoring receipts."""
from scorelib import *
import random,os
def stream(tag):
    orig=read(D.parent/'results/a100-v1/public_page_manifest.json')
    if tag=='repeat':return orig
    data=read(D/'manifest.json')
    assert sha(D/'manifest.json')==read(D/'shift/plan.json')['freeze']['manifest']
    assert {k:len(v) for k,v in data.items()}==dict(test=160,val=30,pool1=50,pool2=50,pool3=50)
    flat=[b for pp in data.values() for p in pp for b in p['blocks']]
    for k in ['id','source_sha256','group','pixel']:
        assert len(set(x[k] for x in flat))==len(flat)==2720
    assert not {b['source_sha256'] for pp in orig.values() for p in pp for b in p['blocks']}&{b['source_sha256'] for b in flat}
    assert not {b['label'].casefold() for pp in orig.values() for p in pp for b in p['blocks']}&{b['group'] for b in flat}
    if tag=='confirm':
        extra=read(D/'confirm/plan.json')['reserve']
        assert extra['test']==sha(D/'reserve/manifest.json') and extra['images']==sha(D/'reserve/ids.json')
        reserved=read(D/'reserve/manifest.json')
        assert Counter((v['topic'],v['style']) for v in reserved)=={(t,j):12 for t in ['arith','letter'] for j in (0,1)}
        union=flat+[b for p in reserved for b in p['blocks']]
        for k in ['id','group','pixel','source_sha256']:assert len(set(b[k] for b in union))==3104
        data['test']=reserved+data['test']
    data['cold']=orig['cold']
    return data
def recover(tag,arm,z,n,q,src,pick):
    ret=[];legacy=tag=='repeat';r=random.Random(z+n if legacy else z+n*1000+90000*(arm=='matched'))
    def errors(b):return sum(b[k] for k in ('miss','extra','wrong'))
    for style in range(3 if legacy else 2):
        a=sorted([b for b in q if b['style']==style],key=lambda b:b['id'])
        if legacy:
            assert len(a)==18
            pairs=[a[i:i+2] for i in range(0,len(a),2)];r.shuffle(pairs)
            if arm=='feedback':pairs.sort(key=lambda pair:sum(errors(b) for b in pair),reverse=True)
            ret.extend(b['id'] for pair in pairs[:5] for b in pair)
        else:
            assert len(a)==25
            r.shuffle(a)
            if arm=='matched':
                for topic in ('arith','letter'):
                    count=sum(src[t]['topic']==topic and src[t]['style']==style for t in pick)
                    ret.extend(b['id'] for b in [p for p in a if src[p['id']]['topic']==topic][:count])
            else:
                if arm=='feedback':a.sort(key=errors,reverse=True)
                ret.extend(b['id'] for b in a[:3])
    return ret if legacy else sorted(ret)
def confirm_choice(z,arm,n,q,src,sel):
    r1=random.Random(z+1000*n);r2=random.Random(z+1000*n+90000)
    expected=[];dec=[]
    for layout in [0,1]:
        area=sorted([p['id'] for p in q if p['style']==layout])
        rank=area.copy();r1.shuffle(rank)
        if arm=='random':expected+=rank[:3];continue
        if arm=='quota':
            errors={r['id']:sum(r[k] for k in ['miss','extra','wrong']) for r in q}
            worst=sorted(rank,key=lambda i:-errors[i])[:3]
            count=sum(src[k]['topic']=='letter' for k in worst)
        elif arm=='prior':
            worst=[];count=1+((z+n+layout)%2)
        else:raise ValueError(arm)
        dec.append(dict(style=layout,heads=worst,letter=count))
        r2.shuffle(area)
        expected+=[i for i in area if src[i]['topic']=='letter'][:count]
        expected+=[i for i in area if src[i]['topic']=='arith'][:3-count]
    assert dec==sel['decisions']
    return sorted(expected)
def audit(tag):
    root=D/tag;legacy=tag=='repeat'
    receipt=read(root/'receipt.json');seal=read(root/'sealed.json');plan=read(root/'plan.json')
    assert sha(root/'sealed.json')==receipt['lock'] and sha(root/'plan.json')==seal['plan']
    assert sha(D/('seal_c.py' if tag=='confirm' else 'seal.py'))==seal['script'] and sha(D/('evaluate_c.py' if tag=='confirm' else 'evaluate.py'))==seal['evaluation']
    if tag=='confirm':
        prog=(D/'evaluate_c.py').read_bytes()
        old=b"sealed['evaluation']==sha(D/'evaluate.py')"
        fixed=b"sealed['evaluation']==sha(D/'evaluate_c.py')"
        assert prog.count(old)==1
        message='self-check filename amendment '+sha(D/'evaluate_fix.py')+' '+hashlib.sha256(prog.replace(old,fixed)).hexdigest()
        for card in (4,5,6,7):
            log=(root/f'eval-{card}.log').read_text(encoding='utf8',errors='replace')
            assert message in log and 'COMPLETED confirm' in log
    for f,h in receipt['outputs'].items():assert sha(root/f)==h,f
    if tag=='repeat':
        assert sha(D/'repeat.py')==plan['code'] and sha(D.parent/'server/code/trial.py')==plan['base']
    else:
        for f,h in plan['version']['code'].items():assert sha((D.parent/'server/code' if f=='trial.py' else D)/f)==h
    data=stream(tag)
    assert read(root/'gpu.json') and all(v['expected']==v['actual'] and v['actual'] in [4,5,6,7] for v in read(root/'gpu.json'))
    choices=[];models={};poolvotes=defaultdict(list)
    for seed in plan['seeds']:
        base=root/str(seed)
        for arm in plan.get('arms',['random','feedback']):
            folder=base/arm
            proof=seal['files'][f'{seed}/{arm}']
            for k,v in proof.items():
                if k.endswith(('.pdparams','.pt')):continue
                assert v==sha(folder/k)
            tree=read(folder/(arm+'_lock.json'))
            if 'cold' in models:assert tree['cold']==models['cold']
            models['cold']=tree['cold']
            earlier='cold';train=[p['id'] for p in data['cold']]
            allpages={p['id']:p for p in data['cold']}
            for n in [1,2,3]:
                k=f'r{n}-{arm}';m=tree[k];pre=tree[earlier]
                assert m==read(folder/f'{k}_done.json')
                det=m['det'];ocr=m['ocr']
                for part in ('ocr','det'):assert m[part]['sha256']==proof[('runs/'+k+'/final.pdparams' if part=='ocr' else 'page_models/'+k+'/detector.pt')]
                assert det['init_sha256']==pre['det']['sha256'] and ocr['initialization_sha256']==pre['ocr']['sha256']
                assert det['epochs']==(80 if legacy else 16)
                assert len((folder/'page_models'/k/'detector_train.csv').read_text().strip().splitlines())==det['epochs']+1
                val=read(folder/f'{k}_calibration.json')
                assert val['det_sha256']==det['sha256'] and val['best']==max(val['table'],key=lambda a:(a['f1'],a['precision'],a['threshold']))
                assert det['threshold']==val['best']['threshold']
                pool=data[f'pool{n}'];src={p['id']:p for p in pool};allpages.update(src)
                obs=read(folder/f'{k}_pool.json')
                assert len(obs)==len(pool)
                for p,r in zip(pool,obs,strict=True):
                    assert p['style']==r['style'];tally(p,r)
                sel=read(folder/f'{k}_selection.json')
                if tag=='confirm':acquired=confirm_choice(seed,arm,n,obs,src,sel)
                else:
                    pick=read(base/'feedback'/f'r{n}-feedback_selection.json')['added']
                    acquired=recover(tag,arm,seed,n,obs,src,pick)
                train+=acquired
                assert len(set(train))==len(train)==30+n*(30 if legacy else 6)
                assert acquired==sel['added'] and train==sel['training_pages'] and sel['previous']==earlier
                assert Counter(src[i]['style'] for i in acquired)==({0:10,1:10,2:10} if legacy else {0:3,1:3})
                labels={f"{u}-{j:03d}":b['label'] for u in train for j,b in enumerate(allpages[u]['blocks'])}
                seen=[]
                for line in (folder/'runs'/k/'Train.txt').read_text(encoding='utf8').splitlines():
                    img,txt=line.rsplit('\t',1);idx=Path(img).stem;assert labels[idx]==txt
                    seen.append(idx)
                assert len(labels)==len(set(seen))==len(seen)==240+n*(240 if legacy else 48)
                assert ocr['steps_per_epoch']==len(seen)//16 and ocr['epochs']==(10 if legacy else 6)
                steps=ocr['steps_per_epoch']*ocr['epochs']
                log=(folder/'runs'/k/'train.log').read_text(encoding='utf8',errors='replace')
                assert max(map(int,re.findall(r'global_step: (\d+)',log)))==steps
                entries=[row for row in obs if row['id'] in acquired]
                for row in obs:
                    poolvotes[seed,n,arm].append(dict(page=row['id'],style=row['style'],topic=src[row['id']].get('topic','old'),added=int(row['id'] in acquired),miss=row['miss'],extra=row['extra'],wrong=row['wrong']))
                labellist=[b['label'] for pid in acquired for b in src[pid]['blocks']]
                choices.append(dict(seed=seed,arm=arm,round=n,pages=len(train),exercises=len(labels),steps=steps,yolo_epochs=det['epochs'],
                      new_pages=len(acquired),new_labels=len(labellist),letters=sum(src[i].get('topic')=='letter' for i in acquired),
                      new_unique=len(set(labellist)),miss=sum(x['miss'] for x in entries),extra=sum(x['extra'] for x in entries),wrong=sum(x['wrong'] for x in entries),
                      data_id=dig([allpages[i]['sha256'] for i in train]),selection=sha(folder/f'{k}_selection.json'),
                      model_id=dig([det['sha256'],ocr['sha256'],det['threshold']]),parent=dig([pre['det']['sha256'],pre['ocr']['sha256'],pre['det']['threshold']]),
                      yolo=det['sha256'],paddle=ocr['sha256'],cfg=ocr['config_sha256']))
                models[(seed,k)]=m;earlier=k
    assert len(models)==1+len(plan['seeds'])*(6 if legacy else 9)
    for key,m in models.items():
        folder=root/'pred'/('cold/cold' if key=='cold' else f'{key[0]}/{key[1]}')
        rec=read(folder/'receipt.json')
        assert rec['lock']==receipt['lock'] and rec['time']>seal['time']
        met=rec['model']
        assert met['det_sha256']==m['det']['sha256'] and met['ocr_sha256']==m['ocr']['sha256'] and met['threshold']==m['det']['threshold']
        assert met['config_sha256']==m['ocr']['config_sha256']
        for file,dg in rec['outputs'].items():assert sha(folder/file)==dg
    csvout(root/'choices.csv',choices)
    csvout(root/'signals.csv',[dict(seed=z,round=r,arm=a,**p) for (z,r,a),v in poolvotes.items() for p in v])
    print('verified',tag,len(models),'models',len(choices),'choices')
    return data,plan,models
if __name__=='__main__':
    import sys
    audit(sys.argv[1])
