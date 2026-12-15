"""A strictly unused 48-page panel with identical eligibility and rendering settings."""
from make_data import *
import make_data as md
def main():
    root=P/'reserve'
    candidates_new=accepted()
    hist,oldid,oldsha=history()
    allsets=read(P/'manifest.json')
    earlier=[b for s in allsets.values() for p in s for b in p['blocks']]
    seen=set(oldid)|{b['id'] for b in earlier}
    keys=set(hist)|{b['group'] for b in earlier};by=set(oldsha)|{b['source_sha256'] for b in earlier}
    pixels={r['pixel'] for r in earlier}
    seed='whole-page-confirm-20261215'
    md.P=root
    f=P/'hme100k.zip';assert sha(f)==read(P/'sheet/freeze.json')['archive']
    with zipfile.ZipFile(f) as z:
        for k in sorted(oldid):pixels.add(prep(z.read(k))[1])
        def gen(topic):
            rng=random.Random(seed+topic);order=sorted(set(candidates_new[topic])-keys);rng.shuffle(order)
            for key in order:
                if key in keys:continue
                options=candidates_new[topic][key];rng.shuffle(options)
                for row in options:
                    if row['id'] in seen:continue
                    b=z.read(row['id']);h=digest(b)
                    if h in by:continue
                    ink,v=prep(b)
                    if v in pixels or ink is None or min(ink.size)<5:continue
                    pixels.add(v);by.add(h);keys.add(key);seen.add(row['id'])
                    yield dict(**row,group=key,source_sha256=h,pixel=v),ink
                    break
        draws={k:gen(k) for k in ('arith','letter')}
        design=[(j,t) for j in (0,1) for t in draws for _ in range(12)];random.Random(seed).shuffle(design)
        pages=[]
        for i,(j,t) in enumerate(design):
            k=f'v3-test-{i:03d}';pages.append(md.build_page(k,j,t,draws[t],random.Random(seed+k),'test'))
    assert len(pages)==48
    write(root/'manifest.json',pages)
    write(root/'ids.json',[dict(id=p['id'],sha256=p['sha256']) for p in pages])
    info=dict(n_pages=48,n_crops=384,master=sha(P/'manifest.json'),test=sha(root/'manifest.json'),images=sha(root/'ids.json'),
              data_seed=seed,filters=sha(P/'catalog.py'),renderer=sha(P/'make_data.py'),code=sha(Path(__file__)))
    write(root/'protocol.json',info)
    with tarfile.open(root/'fresh.tgz','w:gz') as z:
        for page in pages:z.add(root/'sheet/images'/(page['id']+'.jpg'),arcname='sheet/images/'+page['id']+'.jpg')
    print('reserved',sha(root/'fresh.tgz'),sha(root/'protocol.json'))
if __name__=='__main__':main()
