"""Supplemental prediction only. No test annotations, no fitting or model selection."""
import os,sys,time,inspect,hashlib,json,tarfile
from pathlib import Path
A=Path(__file__).resolve().parent;D=A.parents[1];W=D.parent
sys.path.insert(0,str(W/'code'));sys.path.insert(0,str(D/'live_service'))
from overlap import keep
import trial as t
from trial import read,write,get,sha
import torch
def main():
 plan=get(A/'protocol.json')
 assert sha(Path(__file__))==plan['driver'] and sha(t.__file__)==plan['trial'] and sha(D/'live_service/overlap.py')==plan['overlap']
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['WORKSHEET_GPU']=='0'
 torch.cuda.set_per_process_memory_fraction(.105,0)
 t.hardware();t.ENV_PY=A/'paddle-live';t.TEMP=A/'scratch';t.TEMP.mkdir(exist_ok=True)
 t.OUT=A/'out';t.OUT.mkdir(exist_ok=True)
 assert sha(D/'reserve/ids.json')==plan['ids']
 def strip(p):
  path=D/'sheet/images'/(p['id']+'.jpg')
  assert sha(path)==p['sha256']
  return dict(id=p['id'],path=str(path))
 pages=[strip(p) for p in get(D/'reserve/ids.json')]
 warm=[strip(p) for p in get(D/'sheet/train.json')['val'][:6]]
 assert len(pages)==48
 source=inspect.getsource(t.measure)
 assert source.count('for split in ("val","test"):')==1
 source=source.replace('for split in ("val","test"):','for split in ("test",):')
 t.page_counts=lambda page,pred:{}
 t.metrics=lambda rows,pages:dict(n=len(rows))
 t.record=lambda *a,**k:None
 task=[]
 live=D/'live_jobs/live-462cfb5ebd3b'
 assert sha(live/'models.json')==plan['live']
 allm=get(live/'models.json')
 for nm in ['parent','parent-nms','ocr-only']:
  task.append(('deployment',nm,allm[nm],live))
 shift=D/'shift'
 assert sha(shift/'sealed.json')==plan['seal'] and sha(shift/'plan.json')==get(shift/'sealed.json')['plan']
 for seed in plan['seeds']:
  for arm in plan['arms']:
   root=shift/str(seed)/arm;k='r3-'+arm
   mf=root/(arm+'_lock.json')
   assert sha(mf)==get(shift/'sealed.json')['files'][f'{seed}/{arm}'][mf.name]
   task.append((str(seed),k,get(mf)[k],root))
 for i,(group,k,model,root) in enumerate(task):
  t.OUT=A/'out'/group;t.OUT.mkdir(parents=True,exist_ok=True)
  file=t.OUT/k/'test.json';receipt=file.parent/'receipt.json'
  if receipt.exists():
   q=get(receipt)
   assert sha(file)==q['result'] and q['protocol']==sha(A/'protocol.json')
   continue
  program=source
  if model.get('nms_iou'):
   assert model['nms_iou']==.8
   program=program.replace('boxes=[r for r in proposals','proposals=keep(proposals);boxes=[r for r in proposals')
  ctx=dict(vars(t),keep=keep)
  exec(compile(program,'frozen_test','exec'),ctx)
  r=ctx['measure'](k,model,root,dict(test=pages,val=warm))
  assert r['test']['n']==48
  write(receipt,dict(protocol=sha(A/'protocol.json'),model=r,result=sha(file),nms=model.get('nms_iou'),script=hashlib.sha256(program.encode()).hexdigest()))
  print('DONE',i+1,len(task),group,k,time.ctime(),flush=True)
 with tarfile.open(A/'out.tgz','w:gz') as z:
  for f in sorted((A/'out').rglob('*.json')):z.add(f,arcname=f.relative_to(A))
 print('FINISHED',sha(A/'out.tgz'),flush=True)
if __name__=='__main__':main()
