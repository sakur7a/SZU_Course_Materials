"""Single-page CPU classroom adapter for verified Kaggle weights. No training here."""
import os,re,sys
from pathlib import Path
from PIL import Image
from .common import EXP, STATE, digest, read, sha

def registry(version):
    if not re.fullmatch("[a-z0-9-]{1,48}",version): raise ValueError("Invalid version")
    item=read(STATE/'models'/f'{version}.json')
    if item["version"]!=version or digest({k:v for k,v in item.items() if k!="id"})!=item["id"]:
        raise ValueError("Model record changed")
    return item

def normalize(text):
    text=re.sub(r"\\(?:left|right)(?![A-Za-z])","",text)
    for before,after in ((r"\times","*"),(r"\cdot","*"),(r"\div","/")):text=text.replace(before,after)
    return re.sub(r"\s+","",text).translate(str.maketrans({"×":"*","÷":"/","−":"-","·":"*","⋅":"*"}))

class Pipeline:
    def __init__(self,version):
        m=registry(version)
        self.model_version=version
        self.threshold=m['threshold']
        self.release=m['id']
        paths={}
        for k in ("detector","recognizer","config","dictionary"):
            p=(EXP/m[k]["path"]).resolve()
            if sha(p)!=m[k]["sha256"]:raise ValueError(f"{k} hash mismatch")
            paths[k]=p
        import yaml,paddle
        from ultralytics import YOLO
        sys.path.insert(0,str(EXP/'vendor'))
        from ppocr.data.imaug.rec_img_aug import RecResizeImg
        from ppocr.modeling.architectures import build_model
        from ppocr.postprocess import build_post_process
        self.gpu=os.environ.get("WORKSHEET_DEVICE","cpu")=="gpu"
        paddle.set_device("gpu:0" if self.gpu else "cpu")
        self.paddle=paddle
        cfg=yaml.safe_load(paths["config"].read_text(encoding="utf-8"))
        cfg["Global"]["character_dict_path"]=str(paths['dictionary'])
        self.decode=build_post_process(cfg["PostProcess"],cfg["Global"])
        n=len(self.decode.character)
        cfg["Architecture"]["Head"]["out_channels_list"]={"CTCLabelDecode":n,"SARLabelDecode":n+2,"NRTRLabelDecode":n+3}
        self.resize=RecResizeImg(image_shape=[3,48,320])
        self.yolo=YOLO(str(paths['detector']),task="detect")
        self.runner=None
        if "graph" in m:
            from .graph import static_runner
            assert sha(paths['recognizer'].with_name("inference.json"))==m["graph"]
            self.runner=static_runner(paths['recognizer'].parent)
            return
        self.model=build_model(cfg["Architecture"])
        if paths['recognizer'].suffix=='.npz':
            from .compact import restore_state
            restore_state(self.model,paths['recognizer'])
        else:
            miss,extra=self.model.set_state_dict(paddle.load(str(paths['recognizer'])))
            if miss or extra:raise ValueError("Recognizer and checkpoint disagree")
        self.model.eval()
    def recognize(self,images):
        import numpy as np
        with self.paddle.no_grad():
            for i in range(0,len(images),32):
                arrays=[self.resize({"image":np.asarray(im)[:,:,::-1].copy()})["image"] for im in images[i:i+32]]
                data=np.stack(arrays)
                output=self.runner(data) if self.runner is not None else self.model(self.paddle.to_tensor(data))
                yield from self.decode(output)
    def predict(self,image):
        im=image.convert('RGB')
        output=self.yolo.predict(im,imgsz=768,device=0 if self.gpu else "cpu",conf=.001,max_det=36,verbose=False)[0]
        regions,crops=[],[]
        for b,s in zip(output.boxes.xyxy.cpu().numpy(),output.boxes.conf.cpu().numpy()):
            if s<self.threshold or b[2]-b[0]<4 or b[3]-b[1]<4: continue
            x,y,r,h=box=[round(float(v)) for v in b]
            crops.append(im.crop((max(0,x-2),max(0,y-2),min(im.width,r+2),min(im.height,h+2))))
            regions.append(dict(xyxy=box,score=float(s)))
        for row,(text,confidence) in zip(regions,self.recognize(crops),strict=True):
            row.update(text=normalize(text),raw_text=text,ocr_score=float(confidence))
        return sorted(regions,key=lambda x:(x["xyxy"][1]//64,x["xyxy"][0]))
    def health(self):
        im=Image.new('RGB',(256,128),'white')
        assert len(list(self.recognize([im])))==1
        self.predict(im)
        return True

