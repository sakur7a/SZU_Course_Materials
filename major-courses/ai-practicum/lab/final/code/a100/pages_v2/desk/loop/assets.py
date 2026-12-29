"""Transactional public API export. Empty/unreviewed images never become negatives."""
from pathlib import Path
import math,shutil,tempfile,json,os
from PIL import Image
from .common import STATE,digest,write,read,sha
from fastapi import HTTPException
from collections import Counter

def snapshot(client,store,root):
    output=Path(root)/'exports'
    output.mkdir(exist_ok=True)
    stage=Path(tempfile.mkdtemp(dir=output,prefix="staging-"))
    try:
        # An image may have several generations in the external project.
        # Use only the active task. Keep superseded tasks in the raw archive.
        from .isolation import protected
        with store.connect() as db:
            active={q['image_id']:dict(q) for q in db.execute('SELECT image_id,task_id,generation,status FROM queue')}
        parsed=client.export(stage,active=active)
        if not parsed: raise HTTPException(409,"暂无已完成的标注。请先在 Label Studio 提交修订。")
        frozen=set(read(STATE/'holdout.json'))
        versions,lines,seen=[],[],set()
        for folder in ('yolo/images','yolo/labels','ocr/crops'):
            (stage/folder).mkdir(parents=True,exist_ok=True)
        for item in sorted(parsed,key=lambda x:x['task_id']):
            key=item['external_id']
            record=store.image(key)
            original=Path(root)/'originals'/key
            if sha(original)!=key or key in frozen or key in seen: raise ValueError("Invalid or duplicate training page")
            seen.add(key)
            with Image.open(record['path']) as im:
                page=im.convert('RGB')
            if protected(key,page):raise ValueError('受保护的评估页不能进入训练快照')
            page.save(stage/'yolo/images'/f'{key}.png')
            labels=[]
            crops=[]
            if not item['boxes']:raise ValueError("Empty page requires explicit negative review")
            for b in item['boxes']:
                w,h=page.size
                if (b["width"],b["height"])!=(w,h):raise ValueError("Image dimensions changed")
                x,y,r,d=b['xyxy']
                if not (0<=x<r<=w and 0<=y<d<=h):raise ValueError("Invalid rectangle")
                labels.append(f'0 {(x+r)/2/w:.8f} {(y+d)/2/h:.8f} {(r-x)/w:.8f} {(d-y)/h:.8f}')
                if not b['text']:continue
                pts=b['polygon']
                if any(not(-.01<=a<=w+.01 and -.01<=z<=h+.01) for a,z in pts):raise ValueError("Crop outside page")
                size=tuple(max(2,round(math.dist(pts[j],pts[j+1]))) for j in (0,1))
                crop=page.transform(size,Image.Transform.QUAD,[*pts[0],*pts[3],*pts[2],*pts[1]],Image.Resampling.BICUBIC)
                fn=f"crops/{key}-{b['box_id']}.png"
                crop.save(stage/"ocr"/fn)
                crops.append(dict(path=fn,sha256=sha(stage/"ocr"/fn),text=b['text']))
                lines.append(f"{fn}\t{b['text']}")
            txt=stage/'yolo/labels'/f'{key}.txt'
            txt.write_text('\n'.join(labels)+'\n',encoding='utf-8')
            versions.append(dict(original_sha256=key,render_sha256=sha(stage/'yolo/images'/f'{key}.png'),
                annotation_sha256=digest(item["boxes"]),label_sha256=sha(txt),task=item["task_id"],
                annotation=item['annotation_id'],boxes=len(labels),crops=crops,source=item['source']))
        (stage/'ocr/train.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        (stage/'yolo/train.txt').write_text(''.join('./images/'+v['original_sha256']+'.png\n' for v in versions),encoding='utf-8')
        data=dict(records=versions,split="train",holdout_lock=sha(STATE/'holdout.json'),
                  sources=dict(Counter(v["source"] for v in versions)),pages=len(versions),
                  boxes=sum(v['boxes'] for v in versions),ocr_crops=len(lines),raw=sha(stage/'label_studio_raw.json'))
        # Content identity excludes volatile Label Studio timestamps and incomplete tasks.
        version=digest({k:v for k,v in data.items() if k!="raw"})
        write(stage/'manifest.json',dict(id=version,**data),immutable=True)
        target=output/version
        if not target.exists():os.replace(stage,target)
        with store.connect() as db:
            for t in parsed:
                db.execute("UPDATE queue SET status='completed',error=NULL WHERE task_id=? AND image_id=? AND status='awaiting_annotation'",(t['task_id'],t['external_id']))
        return dict(dataset=version,pages=len(versions),boxes=data['boxes'],crops=len(lines),queue=store.stats())
    except (KeyError,ValueError,OSError) as exc:
        raise HTTPException(409,str(exc))
    finally:
        if stage.exists() and stage.parent.resolve()==output.resolve() and stage.name.startswith("staging-"):
            shutil.rmtree(stage)
