from pathlib import Path
A=Path(__file__).resolve().parent;d=A.parent
t=(A/'base.html').read_text(encoding='utf8')
for name,suffix in [('css','</style>'),('html','</main>'),('js','</script>')]:
    assert t.count(suffix)==1
    t=t.replace(suffix,(A/('panel.'+name)).read_text(encoding='utf8')+suffix)
(d/'ui.html').write_text(t,encoding='utf8')
