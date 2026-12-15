"""Local data packaging: HME100K republished train.txt, no private data and no ML."""
from catalog import *
import io,zipfile,tarfile,collections,sqlite3,sys,hashlib
from PIL import Image,ImageOps,ImageDraw,ImageEnhance,ImageFilter
import PIL
S=2240217
def keep(t):
    return t.count('(')==t.count(')') and t[0] not in '+*/.%' and t[-1] not in '+*/-' and '..' not in t and \
        ('=' in t or re.search(r'[\dA-Za-z)][+\-*/<>][(A-Za-z\d]',t)) and t.count('=')<=3 and \
        not re.search(r'(\*\*|%[a-zA-Z]|\(\))',t)
def accepted():
    seen=history()
    a=defaultdict(lambda:defaultdict(list))
    for kind,rows in candidates().items():
        for r in rows:
            t=r['label']
            if not keep(t) or '*s' in t.casefold() or re.search(r'[.][*/+\-=]|%[a-zA-Z0-9]',t):continue
            if kind!='arith' and not ('=' in t and t.count('=')==1 and not t.startswith('=') and not t.endswith('=') and any(c.isdigit() for c in t)):continue
            a['letter' if kind!='arith' else 'arith'][group(t)].append(r)
    return a
def digest(b):return hashlib.sha256(b).hexdigest()
def prep(b):
    with Image.open(io.BytesIO(b)) as inp:
        v=ImageOps.exif_transpose(inp).convert('L')
    pix=digest(str(v.size).encode()+v.tobytes())
    hist=v.histogram()
    def quantile(a):
        target=v.width*v.height*a;total=0
        for j,num in enumerate(hist):
            total+=num
            if total>=target:return j
        return 255
    lo,mid,hi=map(quantile,[.01,.5,.99])
    if hi-mid>1.3*(mid-lo):
        v=ImageOps.invert(v);lo,mid=255-hi,255-mid
    bg=mid-max(3,round(.095*(mid-lo)))
    if bg-lo<9:return None,pix
    ink=v.point([round(255*max(0,min(1,(bg-i)/(bg-lo)))) for i in range(256)])
    crop=ink.point(lambda t:255 if t>58 else 0).getbbox()
    if not crop:return None,pix
    return ink.crop(crop),pix
def build_page(key,style,topic,source,rng,phase):
    side=768
    background=[(250,249,244),(242,245,250)][style]
    page=Image.new("RGB",(side,side),background);draw=ImageDraw.Draw(page)
    shade=rng.randint(128,169)
    draw.text((38,21),'MATHEMATICS     /     CLASS PRACTICE',fill=(shade,)*3)
    draw.line((32,44,736,44),fill=(176,)*3,width=2)
    if style==1:
        for y in [64+i*164 for i in range(5)]:draw.line((30,y,738,y),fill=(157,179,200),width=2)
        for x in (30,384,738):draw.line((x,64,x,720),fill=(157,179,200),width=2)
    blocks=[]
    for j in range(8):
        row,mask=next(source)
        base_x=30+354*(j//4);base_y=64+(j%4)*164
        if style==1:
            draw.text((base_x+9,base_y+9),str(j+1)+'.',fill=(110,120,130))
        mw=rng.randint(229,286);mh=rng.randint(46,73)
        im=ImageOps.contain(mask,(mw,mh)).rotate(rng.uniform(-4.,4.),resample=Image.Resampling.BICUBIC,expand=True)
        if style==1:
            im=ImageEnhance.Contrast(im).enhance(rng.uniform(.78,.95)).filter(ImageFilter.GaussianBlur(rng.uniform(.2,.55)))
        nz=im.point(lambda t:255 if t>28 else 0).getbbox()
        assert nz is not None
        im=im.crop(nz)
        x=base_x+(354-im.width)//2+rng.randint(-14,14)
        y=base_y+(164-im.height)//2+rng.randint(-13,13)
        assert x>base_x+3 and y>base_y+9 and x+im.width<base_x+350 and y+im.height<base_y+160
        ink=rng.randint(19,53)+style*16
        color=(ink,ink,ink+rng.randint(0,10))
        page.paste(color,(x,y,x+im.width,y+im.height),im)
        blocks.append(dict(**row,box=[x,y,x+im.width,y+im.height]))
    out=P/'sheet'/'images'/(key+'.jpg')
    out.parent.mkdir(exist_ok=True,parents=True)
    page.save(out,quality=rng.randint(88,96) if style==0 else rng.randint(70,85))
    txt=out.parent.parent/'labels'/(key+'.txt')
    if phase!='test':
        txt.parent.mkdir(exist_ok=True,parents=True)
        txt.write_text(''.join(f"0 {(x+b)/1536:.8f} {(y+d)/1536:.8f} {(b-x)/768:.8f} {(d-y)/768:.8f}\n" for x,y,b,d in [v['box'] for v in blocks]),encoding='utf8',newline='\n')
    return dict(id=key,style=style,topic=topic,sha256=sha(out),blocks=blocks)
def main():
    f=P/'hme100k.zip';lookup=accepted()
    assert f.stat().st_size==2291350148
    history_groups,hist_ids,hist_sha=history()
    assert len(hist_ids)==8639
    catalog=P.parent/'data/train.txt'
    assert sha(catalog)=='450cb226f4df567c954dfb17f7f804f491b69e4c2e9b54e06f293d52049e5dcb'
    with zipfile.ZipFile(f) as z:
        assert digest(z.read('train.txt'))==sha(catalog)
        sec=set(hist_sha);pix=set()
        for k in sorted(hist_ids):
            _,ph=prep(z.read(k));pix.add(ph)
        print('prior content',len(pix),flush=True)
        def unique(kind):
            rng=random.Random(str(S)+kind)
            keys=sorted(lookup[kind]);rng.shuffle(keys)
            for k in keys:
                assert k not in history_groups
                opts=lookup[kind][k];rng.shuffle(opts)
                for r in opts:
                    b=z.read(r['id']);h=digest(b)
                    if h in sec:continue
                    ink,v=prep(b)
                    if ink is None or v in pix or min(ink.size)<5:continue
                    sec.add(h);pix.add(v)
                    yield dict(**r,group=k,source_sha256=h,pixel=v),ink
                    break
        sources={t:unique(t) for t in ('arith','letter')}
        sets={}
        for phase,counts in [('test',(40,40)),('val',(7,7)),('pool1',(20,5)),('pool2',(20,5)),('pool3',(20,5))]:
            specs=[(j,t) for j in (0,1) for t,num in zip(['arith','letter'],counts) for i in range(num)]
            if phase=='val':specs.extend([(0,'arith'),(1,'letter')])
            random.Random(f'{S} {phase}').shuffle(specs)
            sets[phase]=[]
            for i,(style,topic) in enumerate(specs):
                name=f'v2-{phase}-{i:03d}'
                page=build_page(name,style,topic,sources[topic],random.Random(f'{name}/{S}'),phase)
                sets[phase].append(page)
            print(phase,len(sets[phase]),flush=True)
    pages=[p for rows in sets.values() for p in rows];boxes=[b for p in pages for b in p['blocks']]
    assert len(pages)==len({p['sha256'] for p in pages})==340
    for k in ['id','group','pixel','source_sha256']:assert len({b[k] for b in boxes})==2720
    write(P/'manifest.json',sets)
    test=sets.pop('test')
    hidden=[{'id':q['id'],'sha256':q['sha256']} for q in test]
    write(P/'sheet/train.json',sets)
    write(P/'sheet/test_ids.json',hidden)
    write(P/'sheet/freeze.json',dict(seed=S,manifest=sha(P/'manifest.json'),train=sha(P/'sheet/train.json'),test=sha(P/'sheet/test_ids.json'),
        catalog=sha(catalog),archive=sha(f),renderer=sha(P/'make_data.py'),filters=sha(P/'catalog.py'),PIL=PIL.__version__,
        excluded_hist_ids=len(hist_ids),excluded_hist_groups=len(history_groups),design='Public HME training split only. 50 pages per disjoint batch, 8 crops/page. 2 layouts cross topic, no old crops or formula keys.'))
    for is_test in (False,True):
        target=P/('blind.tgz' if is_test else 'learn.tgz')
        with tarfile.open(target,'w:gz',compresslevel=1) as archive:
            for p in sorted((P/'sheet').rglob('*')):
                if p.is_file() and ('v2-test-' in p.name)==is_test:archive.add(p,arcname=p.relative_to(P).as_posix())
        print(target.name,sha(target),flush=True)
if __name__=='__main__':main()
