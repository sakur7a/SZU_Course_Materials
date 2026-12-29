"""Pair transformed and original inputs at the page level; no new sample count."""
from audit_stats import *
from math import isclose
def main():
 root=A/'stress_scores';cfg=read(A/'stress_plan.json');images=read(root/'inputs.json')
 assert cfg['script']==sha(A/'stress.py') and len(images)==192
 arms=['parent','parent-nms','ocr-only'];conds=['original','shade','blur','resolution']
 data=[];scores=[];checks=[]
 for arm in arms:
    rec=read(root/arm/'receipt.json')
    assert rec['plan']==sha(A/'stress_plan.json') and rec['images']==sha(root/'inputs.json') and rec['conditions']==conds
    assert sha(root/arm/'test.json')==rec['result']
    base=read(A/'out/deployment'/arm/'receipt.json')['model']
    for key in ['det_sha256','ocr_sha256','config_sha256','threshold']:assert rec['model'][key]==base[key]
    raw=read(root/arm/'test.json');assert len(raw)==192
    older=read(A/'out/deployment'/arm/'test.json')
    for i,cond in enumerate(conds):
        current=raw[i*48:(i+1)*48]
        for j,(p,q,f) in enumerate(zip(v,current,images[i*48:(i+1)*48],strict=True)):
            assert q['id']==f['id']==('' if not i else cond+'-')+p['id']
            if not i:
                assert f['sha256']==p['sha256']
                def identity(x):return [(z['box'],z['prediction']) for z in x['predictions']]
                checks.append(int(identity(q)!=identity(older[j])))
            q['id']=p['id']
        score,x,_=metrics(v,current,base['threshold'])
        scores.append(dict(condition=cond,arm=arm,**score));data.append(x)
 print('control pages with changed boxes/strings',sum(checks))
 cube=np.asarray(data)[:,None,:,:]
 val,reps=boot(cube,v,'stress','all');res=[]
 for i,cond in enumerate(conds):
    for a,b,label in [(8+i,i,'new_minus_old'),(8+i,8,'change_vs_original')]:
        diff=reps[:,a]-reps[:,b];low,high=np.percentile(diff,[2.5,97.5]);lb,hb=np.percentile(diff,[2.5/3,100-2.5/3])
        res.append(dict(condition=cond,comparison=label,release=float(val[a,0]),reference=float(val[b,0]),gap=float(val[a,0]-val[b,0]),low=low,high=high,low_three=lb,high_three=hb))
        print(cond,label,*[round(d,3) for d in (val[a,0],val[b,0],val[a,0]-val[b,0],low,high)])
 csvout(S/'conditions.csv',scores);csvout(S/'stress_effects.csv',res)
 write(S/'stress_check.json',dict(n=len(checks),changed=sum(checks)))
 from numbers_review import save
 labels={'original':'原图','shade':'亮度系数 0.50–0.90','blur':'高斯模糊 σ=1.5 px','resolution':'降至 384 像素并 JPEG 压缩后恢复'}
 save('12_同页成像扰动',['处理','比较','发布版F1%','参照F1%','差值（百分点）','逐项下限','逐项上限'],
  [[labels[r['condition']],'同条件新减旧' if r['comparison']=='new_minus_old' else '发布版相对自身原图',*[round(r[k],4) for k in ('release','reference','gap','low','high')]]for r in res])
if __name__=='__main__':main()
