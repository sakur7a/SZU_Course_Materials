from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,random,re
P=Path(__file__).resolve().parent
H=P.parents[1]/'benchmark_probe/kaggle_hme100k/run_records'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def normal(t):
    for l,c in [(r'\times','*'),(r'\div','/'),(r'\cdot','*'),(r'\%','%')]:t=t.replace(l,c)
    return ''.join(t.split()).translate(str.maketrans({'×':'*','÷':'/','−':'-','·':'*','⋅':'*'}))
def group(t):return normal(t).casefold()
def history():
    hist=set();ids=set();digests=set()
    for f in sorted(H.rglob('cohorts.json'))+sorted(H.rglob('public_page_manifest.json')):
        for pages in read(f).values():
            for p in pages:
                for b in p.get('blocks',[p]):
                    if not b['id'].startswith('images/'):continue
                    hist.add(group(b['label']));ids.add(b['id'])
                    digests.add(b.get('source_sha256',b.get('sha256')))
    return hist,ids,digests
def candidates():
    history_groups,oldid,oldsha=history()
    data=defaultdict(list)
    for row in (P.parent/'data/train.txt').read_text(encoding='utf8').splitlines():
        k,t=row.split('\t',1);t=normal(t)
        if group(t) in history_groups or k in oldid:continue
        if not re.fullmatch(r'[0-9A-Za-z=.+*/()<>%-]{4,16}',t) or not set(t)&set('=+*/-<>'):continue
        n=sum(c.isalpha() for c in t)
        kind='arith' if not n else 'single' if n==1 else 'multi'
        data[kind].append(dict(id=k,label=t))
    return data
if __name__=='__main__':
    print([len(z) for z in history()])
    for k,v in candidates().items():
        print(k,len(v),len(set(group(row['label']) for row in v)),Counter(len(row['label']) for row in v))
        print([r['label'] for r in v[:22]])
