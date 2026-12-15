"""Compare confirmed R3 candidates against the active 52027 release, using val only; independent of statistical scoring."""
from scorelib import *
def main():
    incumbent=read(D/'shift/gate.json')['selected']['metrics']
    root=D/'confirm';plan=read(root/'plan.json');val=read(D/'sheet/train.json')['val']
    candidates=[]
    for seed in plan['seeds']:
        path=root/'pred'/str(seed)/'r3-quota'
        q=read(path/'receipt.json')
        assert q['lock']==sha(root/'sealed.json') and q['outputs']['val.json']==sha(path/'val.json')
        stats=metrics(val,read(path/'val.json'),q['model']['threshold'])[0]
        good=(stats['gt']==240 and stats['pages']==30 and stats['map50']>=incumbent['map50'] and stats['ocr']>=incumbent['ocr'] and stats['p95']<=1.2*incumbent['p95'])
        candidates.append(dict(seed=seed,passed=good,metrics=stats))
    win=max([v for v in candidates if v['passed']],key=lambda v:(v['metrics']['f1'],-v['seed']),default=None)
    write(root/'quota_gate.json',dict(reference=incumbent,candidates=candidates,selected=win,protocol=sha(root/'sealed.json')))
    print('passed',sum(a['passed'] for a in candidates),win)
if __name__=='__main__':main()
