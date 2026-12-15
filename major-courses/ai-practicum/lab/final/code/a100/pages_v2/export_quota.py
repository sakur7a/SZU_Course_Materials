"""Paddle static graph for the validation-gated R3 feedback version. No use of test metrics."""
from pathlib import Path
import os,sys,hashlib,shutil,json,tarfile
D=Path(__file__).resolve().parent;W=D.parent
sys.path.insert(0,str(W/'code'))
import trial as t
from trial import get,sha,write
def main():
    import paddle,yaml
    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess import build_post_process
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('4','5','6','7')
    paddle.set_device('gpu:0')
    gate=get(D/'quota_gate.json')
    source=D/'confirm'
    assert gate['protocol']==sha(source/'sealed.json')
    assert gate['selected'] and gate['selected']['passed']
    best=gate['selected']['seed']
    key='r3-quota'
    root=source/str(best)/'quota'
    model=get(root/'quota_lock.json')[key]
    ocr=Path(model['ocr']['checkpoint']);cfg=Path(model['ocr']['config']);det=Path(model['det']['path'])
    assert sha(ocr)==model['ocr']['sha256'] and sha(cfg)==model['ocr']['config_sha256'] and sha(det)==model['det']['sha256']
    config=yaml.safe_load(cfg.read_text())
    config['Global']['character_dict_path']=str(W/'vendor/ppocr/utils/dict/ppocrv5_dict.txt')
    dec=build_post_process(config['PostProcess'],config['Global']);n=len(dec.character)
    config['Architecture']['Head']['out_channels_list']={'CTCLabelDecode':n,'SARLabelDecode':n+2,'NRTRLabelDecode':n+3}
    net=build_model(config['Architecture']);missing,extra=net.set_state_dict(paddle.load(str(ocr)))
    assert not missing and not extra
    net.eval();export=D/'static'/key;export.mkdir(exist_ok=True,parents=True)
    specs=[paddle.static.InputSpec(shape=[None,3,48,320],dtype='float32',name='image')]
    static=paddle.jit.to_static(net,input_spec=specs,full_graph=True)
    paddle.jit.save(static,str(export/'inference'))
    shutil.copyfile(det,export/'detector.pt');shutil.copyfile(cfg,export/'training.yml')
    files={f:sha(export/f) for f in ['detector.pt','training.yml','inference.pdiparams','inference.json']}
    ids=get(root/'r3-quota_selection.json')['training_pages']
    manifest=get(D/'sheet/train.json');manifest['cold']=get(W/'base/public_page_manifest.json')['cold']
    keys={p['id']:p['sha256'] for rows in manifest.values() for p in rows}
    dig=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    rec=dict(seed=best,arm=key,files=files,model_id=dig([model['det']['sha256'],model['ocr']['sha256'],model['det']['threshold']]),
             data_id=dig([keys[t] for t in ids]),gate=sha(D/'quota_gate.json'),threshold=model['det']['threshold'],source_model=sha(ocr),selected=ids)
    write(export/'export.json',rec)
    dst=D/'static_quota.tgz'
    with tarfile.open(dst,'w:gz',compresslevel=1) as z:
        for f in list(files)+['export.json']:z.add(export/f,arcname=key+'/'+f)
    print('EXPORTED',best,dst.stat().st_size,sha(dst),flush=True)
if __name__=='__main__':main()
