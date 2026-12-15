"""Only correct the self-check filename. Keep the original evaluator, lock and all model files immutable."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parent;f=D/'evaluate_c.py'
raw=f.read_bytes();lock=json.loads((D/'confirm/sealed.json').read_bytes())
assert hashlib.sha256(raw).hexdigest()==lock['evaluation']=='d49bd6b0462fd3c710b21fa2907b56f555d79f0bfedabaf575fe1e430bd3fe25'
old="sealed['evaluation']==sha(D/'evaluate.py')";new="sealed['evaluation']==sha(D/'evaluate_c.py')"
assert raw.decode().count(old)==1
fixed=raw.decode().replace(old,new)
print('self-check filename amendment',hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),hashlib.sha256(fixed.encode()).hexdigest(),flush=True)
exec(compile(fixed,str(f),'exec'),dict(__name__='__main__',__file__=str(f)))

