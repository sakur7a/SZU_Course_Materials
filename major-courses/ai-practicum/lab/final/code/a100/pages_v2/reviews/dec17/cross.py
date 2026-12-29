"""Cross frozen R3 OCR heads (whole recognizer weights) and fixed saved detections.
No test labels on the server. Re-score own diagonal as a positive control."""
from pathlib import Path
import os,sys,hashlib,time,json,tarfile,subprocess
A=Path(__file__).resolve().parent;D=A.parents[1];W=D.parent
sys.path.insert(0,str(W/'code'))
from trial import read,get,write,sha,normalize
def main():
 import numpy as np,paddle,yaml
 from PIL import Image
 from ppocr.data.imaug.rec_img_aug import RecResizeImg
 from ppocr.modeling.architectures import build_model
 from ppocr.postprocess import build_post_process
 g=os.environ['WORKSHEET_GPU']
 assert g in ('4','5','6','7') and os.environ['CUDA_VISIBLE_DEVICES']==g
 cfg=get(A/'cross_plan.json');R=D/'confirm'
 assert sha(A/'cross.py')==cfg['script'] and sha(R/'sealed.json')==cfg['seal']
 assert sha(R/'receipt.json')==cfg['receipt'] if (R/'receipt.json').exists() else True
 assert sha(D/'reserve/ids.json')==cfg['images']
 seal=get(R/'sealed.json')
 pages=get(D/'reserve/ids.json');imgs=[]
 for p in pages:
    f=D/'sheet/images'/(p['id']+'.jpg')
    assert sha(f)==p['sha256']
    with Image.open(f) as im:imgs.append(im.convert('RGB'))
 paddle.set_device('gpu:0')
 resize=RecResizeImg(image_shape=[3,48,320])
 net=None
 for z in cfg['seeds']:
    out=A/'crossed'/str(z);result=out/'record.json'
    if result.exists():
        q=get(result);assert q['plan']==sha(A/'cross_plan.json')
        assert all(sha(out/f)==h for f,h in q['outputs'].items())
        continue
    source={};evidence={};boxes={}
    for arm in cfg['arms']:
        key=f'{z}/{arm}';k='r3-'+arm;folder=R/key
        f=folder/(arm+'_lock.json');assert sha(f)==seal['files'][key][f.name]
        model=get(f)[k];m=model['ocr']
        assert sha(m['checkpoint'])==m['sha256'] and sha(m['config'])==m['config_sha256']
        source[arm]=m
        f=R/'pred'/str(z)/k/'test.json';assert sha(f)==cfg['detections'][str(z)][arm]
        rows=get(f)[:len(pages)]
        assert [p['id'] for p in pages]==[v['id'] for v in rows]
        boxes[arm]=[]
        for im,row in zip(imgs,rows,strict=True):
            a=[]
            for v in row['predictions']:
                x,y,r,b=v['box']
                crop=im.crop((max(x-2,0),max(y-2,0),min(im.width,r+2),min(im.height,b+2)))
                a.append(resize({'image':np.asarray(crop)[:,:,::-1].copy()})['image'])
            boxes[arm].append(np.stack(a) if a else None)
    if net is None:
        y=yaml.safe_load(read(source['random']['config']))
        y['Global']['character_dict_path']=str(W/'vendor/ppocr/utils/dict/ppocrv5_dict.txt')
        decode=build_post_process(y['PostProcess'],y['Global']);n=len(decode.character)
        y['Architecture']['Head']['out_channels_list']={'CTCLabelDecode':n,'SARLabelDecode':n+2,'NRTRLabelDecode':n+3}
        net=build_model(y['Architecture']);net.eval()
    for o,m in source.items():
        missing,extra=net.set_state_dict(paddle.load(m['checkpoint']));assert not missing and not extra
        net.eval()
        for det,samples in boxes.items():
            rows=[]
            with paddle.no_grad():
                for a in samples:
                    row=[]
                    if a is not None:
                        for j in range(0,len(a),32):
                            row+= [normalize(u) for u,c in decode(net(paddle.to_tensor(a[j:j+32])))]
                    rows.append(row)
            f=out/f'{det}--{o}.json';write(f,rows);evidence[f.name]=sha(f)
    write(result,dict(plan=sha(A/'cross_plan.json'),outputs=evidence,device=g,epochs=0,ocr={k:m['sha256'] for k,m in source.items()}))
    print('COMPLETED CROSS',z,time.ctime(),flush=True)
 with tarfile.open(A/'crossed.tgz','w:gz') as z:
    for f in sorted((A/'crossed').rglob('*.json')):z.add(f,arcname=f.relative_to(A))
 print('CROSS SHA256',sha(A/'crossed.tgz'),flush=True)
if __name__=='__main__':main()
