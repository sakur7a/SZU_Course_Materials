"""Rebuild the 282 exact classroom JPEG pages from the verified public archive. No local ML."""
import json,hashlib,inspect,sys,zipfile,random,textwrap,tarfile,math,contextlib
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageEnhance,ImageFilter
import PIL
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'benchmark_probe/kaggle_hme100k'))
from paired_error_replay import trial as t
meta=D.parent/'benchmark_probe/kaggle_hme100k/run_records/final-mixed-layout-system/whole_page_trial'
m=json.loads((meta/'public_page_manifest.json').read_bytes())
assert PIL.__version__=='13.0.0'
src=inspect.getsource(t.make_pages)
inner=src[src.index('            key, style'):src.index("            result[cohort].append")]
script=compile(textwrap.dedent(inner).replace("row = groups[split][cursor[split]]","row=next(subset)").replace('cursor[split]+=1',''),'<pinned renderer>','exec')
dest=D/'data';(dest/'images').mkdir(exist_ok=True,parents=True)
archive=D/'hme.zip'
if archive.exists():assert archive.stat().st_size==2291350148
sha=t.sha; iou_box=t.iou_box
with zipfile.ZipFile(archive) if archive.exists() else contextlib.nullcontext() as z:
    for cohort,rows in m.items():
        for i,page in enumerate(rows):
            for block in page['blocks']:
                a=z.read(block['id']) if z else (dest/block['id']).read_bytes()
                assert hashlib.sha256(a).hexdigest()==block['source_sha256']
                if z:(dest/block['id']).write_bytes(a)
            ctx={**globals(),"subset":iter(page['blocks']),"seen":set(),"table":dest/'train.txt',"TEMP":dest,"PAGE_SEED":t.PAGE_SEED}
            exec(script,ctx)
            assert ctx['blocks']==page['blocks'] and sha(ctx['f'])==page['sha256'],page['id']
        print(cohort,len(rows),flush=True)
with tarfile.open(D/'pages.tar','w') as archive:
    archive.add(dest/'pages',arcname='pages')
print('OK',sha(D/'pages.tar'))

