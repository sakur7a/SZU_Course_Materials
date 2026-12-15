"""A100 rerun of the HME100K matched-budget experiment."""

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import urlopen


SOURCE_COMMIT = "109a5eedf5a2996b932d737bf062a8149c7decd9"
WEIGHT_NAME = "PP-OCRv5_server_rec_pretrained.pdparams"
WEIGHT_URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/" + WEIGHT_NAME
WEIGHT_SHA = "8ce5dfc1294af6ee680d562841a9909257d6a9a9242387c2e8dc50ea8f647143"
CATALOG_SHA = "450cb226f4df567c954dfb17f7f804f491b69e4c2e9b54e06f293d52049e5dcb"
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/hme100k_trial")
TEMP = Path("/tmp/hme100k_trial")
SOURCE = TEMP / f"PaddleOCR-{SOURCE_COMMIT}"
ENV_PY = TEMP / "venv/bin/python"
TRAIN_PYTHON = "3.12.13"
UV_RELEASE = "0.11.16"
UV_ARCHIVE_NAME = "uv-x86_64-unknown-linux-gnu.tar.gz"
UV_ARCHIVE_SHA = "74947fe2c03315cf07e82ab3acc703eddef01aba4d5232a98e4c6825ec116131"
CONFIG_NAME = "configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml"
BATCH = 16
SEED0 = 20261129
SEEDS = (20261130, 20261201, 20261202)
NUMERIC = r"[0-9]+(?:\.[0-9]+)?"
SINGLE_STEP = re.compile(rf"{NUMERIC}([+*/-]){NUMERIC}={NUMERIC}")
ARMS = ("random","feedback","uncertainty")
ADDED = 160
# Previously scored public development formulas from the HME pilot. Exclude their groups.
PILOT_FORMULAS = frozenset((
    "1*13=13 105-1=104 135/5=27 140-90=50 18*2=36 18+35=53 229-13=216 24-6=18 "
    "243-205=38 30/80=37.5 337-13=324 337-229=108 41-23=18 43-7=36 45-27=18 467-3=464 "
    "49+4=53 5*60=300 500*2=1000 53-3=50 545-467=78 545-5=540 687-432=255 7*7=49"
).split())


def sha(path):
    with Path(path).open("rb") as file:
        digest = hashlib.sha256()
        for data in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def record(stage, **details):
    value = {"stage": stage, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **details}
    write(OUT / ((MODE+"-progress.json") if MODE in ("feedback","random") else "progress.json"), value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def normalize(text):
    text = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", text)
    for before, after in ((r"\times", "*"), (r"\cdot", "*"), (r"\div", "/")):
        text = text.replace(before, after)
    return re.sub(r"\s+", "", text).translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "·": "*", "⋅": "*"}))








def train(name, train_rows, validation, weights, epochs, rate, seed):
    job = OUT / "runs" / name
    scratch = TEMP / "runs" / name
    job.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    order = train_rows[:]
    random.Random(seed).shuffle(order)
    exposures = ((len(order) + BATCH - 1) // BATCH) * BATCH
    order += order[:exposures - len(order)]
    labels = {key: job / f"{key}.txt" for key in ("Train", "Eval")}
    for key, rows in (("Train", order), ("Eval", validation)):
        labels[key].write_text("".join(f"{r['image']}\t{r['label']}\n" for r in rows), encoding="utf-8")
    config_text = subprocess.check_output([str(ENV_PY), "-c",
        "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))))",
        str(SOURCE / CONFIG_NAME)], text=True)
    cfg = json.loads(config_text)
    steps = exposures // BATCH
    cfg["Global"].update(use_gpu=True, distributed=False, epoch_num=epochs, seed=seed,
        save_model_dir=str(scratch), pretrained_model=str(weights.with_suffix("")), checkpoints=None,
        character_dict_path=str(SOURCE / "ppocr/utils/dict/ppocrv5_dict.txt"), save_epoch_step=9999,
        eval_batch_step=[0, steps], print_batch_step=min(10, steps), use_visualdl=False,
        cal_metric_during_train=True, use_amp=True, amp_level="O1", scale_loss=1024.0, use_dynamic_loss_scaling=True)
    cfg["Optimizer"]["lr"].update(learning_rate=rate, warmup_epoch=1)
    for section in ("Train", "Eval"):
        is_train = section == "Train"
        transforms = [{"DecodeImage": {"img_mode": "BGR", "channel_first": False}}]
        if is_train:
            transforms.append({"RecAug": {"tia_prob": 0.0, "crop_prob": 0.0, "reverse_prob": 0.1,
                "noise_prob": 0.2, "jitter_prob": 0.1, "blur_prob": 0.1, "hsv_aug_prob": 0.2}})
        transforms.extend([{"MultiLabelEncode": {"gtc_encode": "NRTRLabelEncode"}},
            {"RecResizeImg": {"image_shape": [3, 48, 320]}},
            {"KeepKeys": {"keep_keys": ["image", "label_ctc", "label_gtc", "length", "valid_ratio"]}}])
        cfg[section] = {"dataset": {"name": "SimpleDataSet", "data_dir": "/", "label_file_list": [str(labels[section])],
            "transforms": transforms}, "loader": {"shuffle": is_train, "drop_last": is_train,
            "batch_size_per_card": BATCH, "num_workers": 2, "use_shared_memory": False}}
    config = job / "training.yml"
    # Use YAML serialization so small floating-point rates retain their numeric type.
    subprocess.run([str(ENV_PY), "-c", "import json, sys, yaml; cfg = json.load(sys.stdin); data = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True); restored = yaml.safe_load(data); assert restored == cfg and isinstance(restored['Optimizer']['lr']['learning_rate'], float); open(sys.argv[1], 'w', encoding='utf-8').write(data)", str(config)],
                   input=json.dumps(cfg, ensure_ascii=False), text=True, encoding="utf-8", check=True)
    record("training", run=name, steps_per_epoch=steps, epochs=epochs, train_examples=len(train_rows))
    with (job / "train.log").open("w", encoding="utf-8") as log:
        trained = subprocess.run([str(ENV_PY), "-u", "tools/train.py", "-c", str(config)], cwd=SOURCE,
                                 stdout=log, stderr=subprocess.STDOUT)
    if trained.returncode:
        from collections import deque
        with (job / "train.log").open(encoding="utf-8", errors="replace") as failed_log:
            print("".join(deque(failed_log, maxlen=60)), file=sys.stderr, flush=True)
        trained.check_returncode()
    output = job / "final.pdparams"
    shutil.copyfile(scratch / "latest.pdparams", output)
    result = {"checkpoint": str(output), "sha256": sha(output), "config": str(config),
              "config_sha256": sha(config), "initialization_sha256": sha(weights),
              "train_list_sha256": sha(labels["Train"]), "steps_per_epoch": steps, "epochs": epochs,
              "selection": "fixed final epoch"}
    write(job / "model.json", result)
    return result


def edit_distance(target, predicted):
    previous = list(range(len(predicted) + 1))
    for row, expected in enumerate(target, 1):
        current = [row]
        for col, actual in enumerate(predicted, 1):
            current.append(min(previous[col] + 1, current[-1] + 1, previous[col-1] + (expected != actual)))
        previous = current
    return previous[-1]


def predict_worker(request_path):
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import paddle
    import yaml
    from PIL import Image, ImageOps
    from ppocr.data.imaug.rec_img_aug import RecResizeImg
    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess import build_post_process

    request = json.loads(read(request_path))
    models, rows = request["models"], request["rows"]
    paddle.set_device("gpu:0")
    first_model = next(iter(models.values()))
    cfg = yaml.safe_load(read(first_model["config"]))
    cfg["Global"]["character_dict_path"]=str(SOURCE/"ppocr/utils/dict/ppocrv5_dict.txt")
    decode = build_post_process(cfg["PostProcess"], cfg["Global"])
    count = len(decode.character)
    cfg["Architecture"]["Head"]["out_channels_list"] = {"CTCLabelDecode": count, "SARLabelDecode": count+2, "NRTRLabelDecode": count+3}
    recognizer = build_model(cfg["Architecture"])
    recognizer.eval()
    resize = RecResizeImg(image_shape=[3, 48, 320])
    batches = []
    for start in range(0, len(rows), 32):
        arrays = []
        for row in rows[start:start+32]:
            with Image.open(row["image"]) as image:
                frame = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))[:, :, ::-1].copy()
            arrays.append(resize({"image": frame})["image"])
        batches.append(np.stack(arrays))
    for name, model in models.items():
        if sha(model["checkpoint"]) != model["sha256"]:
            raise ValueError(f"Frozen weight changed: {name}")
        recognizer.set_state_dict(paddle.load(model["checkpoint"]))
        guesses = []
        with paddle.no_grad():
            for inputs in batches:
                guesses.extend(decode(recognizer(paddle.to_tensor(inputs))))
        result = []
        for row, (text, score) in zip(rows, guesses, strict=True):
            prediction = normalize(text)
            result.append({**row, "prediction": prediction, "confidence": float(score),
                           "distance": edit_distance(row["label"], prediction)})
        write(Path(request["output_dir"]) / f"{name}.json", result)


def predict(models, rows, scope):
    output = OUT / scope
    request = TEMP / f"{scope}.json"
    write(request, {"models": models, "rows": rows, "output_dir": str(output)})
    record(scope, examples=len(rows), models=list(models))
    subprocess.run([str(ENV_PY), "-u", str(Path(__file__).resolve()), "score", str(request)], check=True)
    return {name: json.loads(read(output / f"{name}.json")) for name in models}














def boxed_rows(pages, scope, boxes=None):
    from PIL import Image
    result = []
    for page in pages:
        with Image.open(page["path"]) as img:
            items = page["blocks"] if boxes is None else boxes[page["id"]]
            for i,item in enumerate(items):
                x,y,w,h=item["box"]; f=TEMP/"crops"/scope/f"{page['id']}-{i:03d}.png"
                f.parent.mkdir(parents=True,exist_ok=True)
                img.crop((max(0,x-2),max(0,y-2),min(img.width,w+2),min(img.height,h+2))).save(f)
                result.append({"id":f.stem,"page":page["id"],"image":str(f),"label":item.get("label",""),
                               "box":item["box"], "score":item.get("score",1.)})
    return result




def yolo_train(name,pages,val,weights,epochs,seed):
    import gc, torch
    from ultralytics import YOLO
    area=TEMP/"detector"/name
    area.mkdir(parents=True,exist_ok=True)
    for tag,group in (("train",pages),("val",val)):
        (area/f"{tag}.txt").write_text("".join(p["path"]+"\n" for p in group),encoding="utf-8")
    cfg=area/"data.yaml"
    cfg.write_text(f"path: {area}\ntrain: train.txt\nval: val.txt\nnames: ['expression']\n",encoding="utf-8")
    model=YOLO(str(weights))
    record("yolo_training",run=name,pages=len(pages),epochs=epochs)
    model.train(data=str(cfg), epochs=epochs, imgsz=768, batch=8, workers=2, device=0, seed=seed,
                patience=epochs+2, project=str(area), name="fit", exist_ok=False, save=True,
                deterministic=False, amp=False, mosaic=0.0, fliplr=0.0, hsv_h=0.0,
                close_mosaic=0, plots=False, verbose=False, optimizer="AdamW", lr0=.001,
                warmup_epochs=0.0, translate=.035, scale=.20)
    final=area/"fit"/"weights"/"best.pt"
    csv=area/"fit"/"results.csv"
    if not final.is_file() or len(read(csv).strip().splitlines())!=epochs+1: raise ValueError(f"Missing final training epoch: {name}")
    dest=OUT/"page_models"/name
    dest.mkdir(parents=True,exist_ok=True)
    f=dest/"detector.pt"
    shutil.copyfile(final,f); shutil.copyfile(csv,dest/"detector_train.csv")
    del model; gc.collect(); torch.cuda.empty_cache()
    return {"path":str(f),"sha256":sha(f),"init_sha256":sha(weights),"epochs":epochs}


def detector_predictions(artifact,pages,conf=None):
    import gc, torch
    from ultralytics import YOLO
    if sha(artifact["path"])!=artifact["sha256"]: raise ValueError("detector hash drift")
    model=YOLO(artifact["path"])
    out={}
    outputs=model.predict([p["path"] for p in pages],device=0,imgsz=768,batch=8,stream=True,
                          verbose=False,conf=artifact["threshold"] if conf is None else conf,max_det=36)
    for p, pred in zip(pages,outputs,strict=True):
        assert Path(pred.path).stem==p["id"]
        boxes=pred.boxes.xyxy.cpu().numpy(); scores=pred.boxes.conf.cpu().numpy()
        out[p["id"]]=[{"box":[int(round(float(v))) for v in box],"score":float(s)}
                      for box,s in zip(boxes,scores,strict=True) if box[2]-box[0]>=4 and box[3]-box[1]>=4]
    del outputs, model; gc.collect(); torch.cuda.empty_cache()
    return out


def iou_box(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return w*h/max(1,aa+bb-w*h)


def page_counts(page,pred):
    left=set(range(len(page["blocks"]))); correct=wrong=extra=0
    for x in sorted(pred,key=lambda t:-t["score"]):
        j=max(sorted(left),key=lambda j:iou_box(x["box"],page["blocks"][j]["box"]),default=None)
        if j is not None and iou_box(x["box"],page["blocks"][j]["box"])>=.5:
            left.remove(j)
            if normalize(x["prediction"])==page["blocks"][j]["label"]: correct+=1
            else: wrong+=1
        else: extra+=1
    return {"tp":correct,"wrong":wrong,"miss":len(left),"extra":extra,"gt":len(page["blocks"]),"pred":len(pred)}


CONF_GRID=(.003,.005,.01,.02,.04,.06,.10,.15,.20,.30,.40,.50)
def calibration_table(val, predictions):
    results=[]
    for threshold in CONF_GRID:
        matched=actual=proposed=0
        for page in val:
            obs=[dict(p,prediction="") for p in predictions[page["id"]] if p["score"]>=threshold]
            c=page_counts(page,obs)
            matched+=c["tp"]+c["wrong"]; actual+=c["gt"]; proposed+=c["pred"]
        results.append(dict(threshold=threshold,tp=matched,gt=actual,pred=proposed,
            f1=2*matched/max(1,actual+proposed),recall=matched/max(1,actual),precision=matched/max(1,proposed)))
    return results


def calibrate(name, artifact,val):
    predictions=detector_predictions(artifact,val,conf=.001)
    table=calibration_table(val,predictions)
    best=max(table,key=lambda z:(z["f1"],z["precision"],z["threshold"]))
    details=dict(table=table,best=best,scope="validation only",det_sha256=artifact["sha256"])
    write(OUT/f"{name}_calibration.json",details)
    write(OUT/f"{name}_val_boxes.json",predictions)
    artifact["threshold"]=best["threshold"]
    if name=="cold" and min(best["recall"],best["precision"])<.60:
        raise RuntimeError("Cold detector failed preregistered validation precision/recall gate")
    return artifact


def score_pages(model,pages,scope):
    boxes=detector_predictions(model["det"],pages)
    crop_rows=boxed_rows(pages,scope,boxes)
    recognized=predict({"ocr":model["ocr"]},crop_rows,scope+"_detail")["ocr"] if crop_rows else []
    by_page=defaultdict(list)
    for row in recognized: by_page[row["page"]].append(row)
    result=[]
    for p in pages:
        preds=by_page[p["id"]]
        result.append({"id":p["id"],"style":p["style"],"predictions":preds,**page_counts(p,preds)})
    write(OUT/f"{scope}.json",result)
    return result


def uncertainty_page_view(row):
    # Copy only information present at deployment; gold match fields never enter this selector.
    return {"id":row["id"],"style":row["style"],"predictions":[
        (str(p["prediction"]),float(p["confidence"]),float(p["score"])) for p in row["predictions"]]}


def uncertainty_signature(p):
    text,ocr,det=p
    length=0 if len(text)<=7 else (1 if len(text)<=10 else 2)
    operator="next"  # no recognized operator
    for mark in "+-*/":
        if mark in text:
            operator=mark
            break
    return (length,operator)


def pair_keys(rows, style):
    # ID encodes pairing, not a supplied candidate annotation. The policy receives paired
    # sample IDs per style and sees no block counts, labels, or error fields in this arm.
    pairs = defaultdict(list)
    for row in sorted((r for r in rows if r["style"]==style),key=lambda r:r["id"]):
        pair = int(row["id"].rsplit("-",1)[1])//6
        pairs[pair].append(row)
    assert list(pairs)==list(range(9)) and all(len(v)==2 for v in pairs.values())
    return list(pairs.values())


def select_uncertain(rows,seed):
    rng=random.Random(seed); chosen=[]
    for style in range(3):
        pairs=pair_keys(rows,style)
        rng.shuffle(pairs)
        counts=Counter()
        def row_features(row):
            pred=row["predictions"]
            unc=sorted((1-min(1,max(0,min(o,d))) for _,o,d in pred),reverse=True)[:3]
            return sum(unc)/len(unc) if unc else 0., set(uncertainty_signature(x) for x in pred)
        def priority(pair):
            parts=[row_features(row) for row in pair]
            bins=sorted(parts[0][1]|parts[1][1])
            diversity=sum(1/(1+counts[b]) for b in bins)/len(bins) if bins else 0.
            return .9*(parts[0][0]+parts[1][0])/2+.1*diversity
        for _ in range(5):
            pair=max(pairs,key=priority)
            pairs.remove(pair)
            counts.update(set.union(*(row_features(row)[1] for row in pair)))
            chosen.extend(row["id"] for row in pair)
    assert len(set(chosen))==30
    return chosen


def select_round(q,seed,arm):
    if arm=="uncertainty": return select_uncertain([uncertainty_page_view(row) for row in q],seed)
    rng=random.Random(seed); chosen=[]
    for style in range(3):
        pairs=pair_keys(q,style)
        rng.shuffle(pairs)
        if arm=="feedback":
            pairs.sort(key=lambda pair:sum(r["wrong"]+r["miss"]+r["extra"] for r in pair),reverse=True)
        chosen.extend(r["id"] for pair in pairs[:5] for r in pair)
    assert len(set(chosen))==30
    return chosen


POLICIES={"top3_mix":(3,.10),"diversity":(3,.45),"mean_mix":(0,.10)}
DEFAULT_POLICY="top3_mix"

def choose_screen_policy(rows,seed,name):
    if name=="random": return select_round(rows,seed,"random")
    top, weight=POLICIES[name]
    chosen=[]; rng=random.Random(seed)
    for style in range(3):
        pairs=pair_keys(rows,style); rng.shuffle(pairs); coverage=Counter()
        def calc(pair):
            bins=set(); values=[]
            for row in pair:
                pred=row["predictions"]
                us=sorted((1-min(1,max(0,min(o,d))) for _,o,d in pred),reverse=True)
                us=us[:top] if top else us
                values.append(mean(us) if us else 0.)
                bins.update(uncertainty_signature(p) for p in pred)
            return mean(values),sorted(bins)
        features={tuple(r["id"] for r in p):calc(p) for p in pairs}
        def priority(p):
            unc,bins=features[tuple(r["id"] for r in p)]
            return (1-weight)*unc + weight*(mean(1/(1+coverage[b]) for b in bins) if bins else 0.)
        for _ in range(5):
            p=max(pairs,key=priority); pairs.remove(p)
            coverage.update(features[tuple(r["id"] for r in p)][1])
            chosen.extend(r["id"] for r in p)
    assert len(chosen)==len(set(chosen))==30
    return chosen

SCREEN_LOCK = {'exact_notebook': 'sakur7a/hme100k-tpu-policy-screen/1', 'source_sha256': 'dcfec196dbea7d1cecd1b1abe2fe102b180656d05e803b914d153796d9ab5d74', 'decision_sha256': '6fd7b27c80cac37a7c0d3ba1a5641796a4d0ef87cd7f231c67e61fe528ba8bc0', 'method': 'top3_mix', 'reason': 'surrogate_below_gate'}
GPU_ARMS = ("random","selected")



PAGE_SEED = 20261229
COLD_DET_EPOCHS = 160
ROUND_DET_EPOCHS = 80
OUT = Path("/kaggle/working/whole_page_trial")

# Standalone replay appended to the original training code by build.py.
OUT = Path("/kaggle/working/page_audit")
LOCK = "f7e51134864b819b6a3b1cfd442a836f2fbe16f5a3e91d2e060b7e9da4d121b7"
COMPACT = "r3-feedback-lite"

def compact_state(model, dest):
    import numpy as np
    saved = {}
    for name, t in model.state_dict().items():
        if name.startswith(("head.gtc_head.", "head.before_gtc.")):
            continue
        a = t.numpy()
        if a.dtype == np.float32 and a.ndim >= 2:
            a = a.astype(np.float16)
            assert np.isfinite(a).all(), name
        saved[name] = a
    np.savez(dest, **saved)

def restore_state(model, src):
    import numpy as np
    import paddle
    full = model.state_dict()
    with np.load(src, allow_pickle=False) as data:
        assert set(data.files) == {k for k in full if not k.startswith(("head.gtc_head.", "head.before_gtc."))}
        for k in data.files:
            a = data[k]
            if a.dtype == np.float16:
                a = a.astype(np.float32)
            assert tuple(full[k].shape) == a.shape
            full[k] = paddle.to_tensor(a)
    model.set_state_dict(full)

def audit_ocr(request):
    import numpy as np
    import paddle, yaml
    from PIL import Image
    sys.path.insert(0,str(SOURCE))
    from ppocr.data.imaug.rec_img_aug import RecResizeImg
    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess import build_post_process
    paddle.set_device('gpu:0')
    cfg=yaml.safe_load(read(request["config"]))
    cfg["Global"]["character_dict_path"]=str(SOURCE/"ppocr/utils/dict/ppocrv5_dict.txt")
    decode=build_post_process(cfg["PostProcess"], cfg["Global"])
    n=len(decode.character)
    cfg['Architecture']['Head']['out_channels_list']={'CTCLabelDecode':n,'SARLabelDecode':n+2,'NRTRLabelDecode':n+3}
    model=build_model(cfg["Architecture"])
    model.set_state_dict(paddle.load(request["checkpoint"]))
    model.eval()
    if request["lite"]:
        dst=OUT/"recognizer.npz"
        compact_state(model,dst)
        model=build_model(yaml_arch(request["config"],n))
        restore_state(model,dst)
        model.eval()
    resize=RecResizeImg(image_shape=[3,48,320])
    print("@OK",flush=True)
    for line in sys.stdin:
        path, boxes=json.loads(line)
        with Image.open(path) as image:
            im=image.convert("RGB")
        items=[]
        for x,y,r,b in boxes:
            crop=im.crop((max(0,x-2),max(0,y-2),min(im.width,r+2),min(im.height,b+2)))
            items.append(resize({"image":np.asarray(crop)[:,:,::-1].copy()})["image"])
        guesses=[]
        with paddle.no_grad():
            for start in range(0,len(items),32):
                guesses.extend(decode(model(paddle.to_tensor(np.stack(items[start:start+32])))))
        print("@"+json.dumps([(normalize(t),float(s)) for t,s in guesses]),flush=True)

def yaml_arch(config,n):
    import yaml
    arch=yaml.safe_load(read(config))["Architecture"]
    arch['Head']['out_channels_list']={'CTCLabelDecode':n,'SARLabelDecode':n+2,'NRTRLabelDecode':n+3}
    return arch

def reply(proc):
    for line in proc.stdout:
        if line.startswith("@"): return line.strip()[1:]
        print(line.strip(),flush=True)
    raise RuntimeError("Paddle worker exited: "+str(proc.wait()))

def metrics(rows, pages):
    import numpy as np
    # One class. Confidence-ranked, greedy 1:1 matches at IoU .5, 101 recall thresholds.
    pairs=[]
    for row, page in zip(rows,pages,strict=True):
        assert row["id"]==page["id"]
        remaining=set(range(len(page['blocks'])))
        for pred in sorted(row['proposals'],key=lambda p:-p['score']):
            i=max(sorted(remaining),key=lambda j:iou_box(pred['box'],page['blocks'][j]['box']),default=None)
            ok=i is not None and iou_box(pred['box'],page['blocks'][i]['box'])>=.5
            if ok: remaining.remove(i)
            pairs.append((pred["score"],int(ok)))
    out={k:sum(r[k] for r in rows) for k in ("tp","wrong","miss","extra","gt","pred")}
    hits=np.cumsum([hit for score,hit in sorted(pairs,key=lambda x:-x[0])])
    pr=hits/np.arange(1,len(hits)+1)
    ap=np.mean([pr[hits*100 >= r*out['gt']].max(initial=0) for r in range(101)])
    times=[r["ms"] for r in rows]
    out.update(map50=float(ap),ocr_accuracy=out['tp']/max(1,out['tp']+out['wrong']),
               f1=2*out['tp']/(out['gt']+out['pred']),p50_ms=float(np.median(times)),
               latency_p95_ms=float(np.percentile(times,95)),pages=len(rows))
    return out

def measure(name, base, root, splits):
    import gc, torch
    from ultralytics import YOLO
    original=name.removesuffix("-lite")
    det=root/"page_models"/original/"detector.pt"
    ocr=root/"runs"/original/"final.pdparams"
    cfg=root/"runs"/original/"training.yml"
    assert sha(det)==base["det"]["sha256"] and sha(ocr)==base["ocr"]["sha256"]
    assert sha(cfg)==base["ocr"]["config_sha256"]
    request=TEMP/"load.json"
    write(request,dict(config=str(cfg),checkpoint=str(ocr),lite=name==COMPACT))
    yolo=YOLO(str(det),task='detect')
    threshold=base["det"]["threshold"]
    def predict_one(page):
        start=time.perf_counter()
        res=yolo.predict(page["path"],imgsz=768,device=0,conf=.001,max_det=36,verbose=False)[0]
        proposals=[{"box":[round(float(x)) for x in b],"score":float(s)} for b,s in
                   zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy(),strict=True)
                   if b[2]-b[0]>=4 and b[3]-b[1]>=4]
        boxes=[r for r in proposals if r["score"]>=threshold]
        proc.stdin.write(json.dumps([page["path"],[r['box'] for r in boxes]])+"\n")
        proc.stdin.flush()
        guesses=json.loads(reply(proc))
        preds=[dict(r,prediction=t,confidence=s) for r,(t,s) in zip(boxes,guesses,strict=True)]
        ms=(time.perf_counter()-start)*1000
        return dict(id=page["id"],ms=ms,proposals=proposals,predictions=preds,**page_counts(page,preds))
    with subprocess.Popen([str(ENV_PY),"-u",str(Path(__file__).resolve()),"audit_ocr",str(request)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        try:
            if reply(proc)!="OK": raise RuntimeError("OCR handshake failed")
            for p in splits["val"][:6]: predict_one(p)
            if name==COMPACT: ocr=OUT/"recognizer.npz"
            report=dict(detector_bytes=det.stat().st_size,recognizer_bytes=ocr.stat().st_size,
                        det_sha256=sha(det),ocr_sha256=sha(ocr),config_sha256=sha(cfg),threshold=threshold)
            for split in ("val","test"):
                rows=[predict_one(p) for p in splits[split]]
                write(OUT/name/(split+".json"),rows)
                report[split]=metrics(rows,splits[split])
                record("measured",model=name,split=split,metrics=report[split])
        finally:
            proc.stdin.close()
    assert proc.returncode==0
    del yolo
    gc.collect()
    torch.cuda.empty_cache()
    return report



"""A100 matched rerun and separate public Label Studio handoff. Generated with build.py."""
WORK=Path(os.environ["WORK"])
SOURCE=WORK/"vendor"
ENV_PY=WORK/"paddle-python"
INITIAL=WORK/"base"
MODE=sys.argv[1] if len(sys.argv)>1 else "help"
AREA=WORK/"results"/"a100-v1"
OUT=AREA
TEMP=WORK/"tmp"/("job-"+MODE)
TEMP.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
def get(path):return json.loads(read(path))
def init_model(name="cold"):
    assert sha(INITIAL/"page_model_lock.json")==LOCK
    m=get(INITIAL/"page_model_lock.json")["models"][name]
    for part,key,fn,check in (("det","path",INITIAL/"page_models"/name/"detector.pt","sha256"),
            ("ocr","checkpoint",INITIAL/"runs"/name/"final.pdparams","sha256"),
            ("ocr","config",INITIAL/"runs"/name/"training.yml","config_sha256")):
        assert sha(fn)==m[part][check]
        m[part][key]=str(fn)
    return m

def data():
    raw=INITIAL/"public_page_manifest.json"
    assert sha(raw)==get(INITIAL/"page_model_lock.json")["cohorts_sha256"]
    sets=get(raw)
    target=TEMP/"pages"
    if not (target/"images").exists():
        shutil.copytree(WORK/"data/pages",target,dirs_exist_ok=True)
    for tag,pages in sets.items():
        for p in pages:
            image=target/"images"/(p["id"]+".jpg")
            assert sha(image)==p["sha256"]
            p["path"]=str(image)
            annotations="".join(f"0 {(a+r)/1536:.8f} {(b+d)/1536:.8f} {(r-a)/768:.8f} {(d-b)/768:.8f}\n"
                  for a,b,r,d in (q["box"] for q in p["blocks"]))
            assert annotations==read(target/"labels"/(p["id"]+".txt"))
    return sets

def hardware():
    import torch,ultralytics
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
    assert ultralytics.__version__=="8.4.0"
    from ultralytics import settings
    settings.update({"sync":False,"wandb":False,"tensorboard":False,"mlflow":False})
    return dict(gpu=torch.cuda.get_device_name(0),device=os.environ["CUDA_VISIBLE_DEVICES"],
        torch=str(torch.__version__),ultralytics=ultralytics.__version__,paddle="3.0.0",python=sys.version.split()[0],
        pip=sha(WORK/"logs/conda-pip.freeze"),paddle_runtime=sha(WORK/"logs/paddle.freeze"))

def driver():
    lock=get(INITIAL/"page_model_lock.json")
    init_model()
    dst=OUT/"public_page_manifest.json"
    shutil.copyfile(INITIAL/"public_page_manifest.json",dst)
    sets=data()
    write(OUT/"protocol.json",dict(script=sha(__file__),source_lock=LOCK,cohorts=sha(dst),seed=PAGE_SEED,
          machine=hardware(),source_commit=SOURCE_COMMIT,
          policy="Within each of three styles choose five 6+10 pairs. Random shuffles, feedback prioritizes total missed + false positives + wrong transcripts simulated by public labels.",
          budget="30 cold pages +30 pages/240 expressions per arm per round, 80 detector epochs and 10 OCR epochs",
          deployment="validation only. Six val warmup pages, batch 1 P95, includes JPEG x2 and IPC, no HTTP.",
          primary="R3 feedback-random matched page micro F1; rerun on previously examined 60-page holdout; two GPU branches from one frozen cold checkpoint"))
    record("data_ready",rounds=3)
def train_arm(arm):
    assert get(OUT/"protocol.json")["script"]==sha(__file__)
    write(OUT/(arm+"-machine.json"),hardware())
    sets=data()
    validation=boxed_rows(sets["val"],"gold")
    active=list(sets["cold"])
    models={"cold":init_model()}
    prev="cold"
    for n in (1,2,3):
        seed=PAGE_SEED+100+n
        name=f"r{n}-{arm}"
        parent=models[prev]
        pool=sets[f"pool{n}"]
        ids={p['id']:p for p in pool}
        done=OUT/(name+"_done.json")
        if done.exists():
            m=get(done)
            assert m['det']['init_sha256']==parent['det']['sha256'] and m['ocr']['initialization_sha256']==parent['ocr']['sha256']
            assert sha(m['det']['path'])==m['det']['sha256'] and sha(m['ocr']['checkpoint'])==m['ocr']['sha256']
            sel=get(OUT/(name+"_selection.json"))
            active.extend(ids[k] for k in sel["added"])
            models[name]=m;prev=name;continue
        q=score_pages(parent,pool,name+"_pool")
        chosen=select_round(q,seed,arm)
        assert Counter((ids[k]['style'],len(ids[k]['blocks'])) for k in chosen)==Counter({(s,c):5 for s in range(3) for c in (6,10)})
        active.extend(ids[k] for k in chosen)
        assert len(active)==30*(1+n) and sum(len(p["blocks"]) for p in active)==240*(1+n)
        sel=dict(previous=prev,added=chosen,training_pages=[p['id'] for p in active])
        write(OUT/(name+"_selection.json"),sel)
        detfile=OUT/(name+"_det.json")
        if detfile.exists():
            det=get(detfile);assert sha(det['path'])==det['sha256'] and det['init_sha256']==parent['det']['sha256']
        else:
            det=calibrate(name,yolo_train(name,active,sets['val'],Path(parent["det"]["path"]),80,seed),sets['val'])
            write(detfile,det)
        ocr=train(name,boxed_rows(active,"gold"),validation,Path(parent["ocr"]["checkpoint"]),10,.00002,seed)
        models[name]=dict(det=det,ocr=ocr)
        write(done,models[name])
        prev=name
        record("completed_round",arm=arm,round=n)
    write(OUT/(arm+"_lock.json"),models)

def finish():
    env=hardware()
    sets=data()
    models={"cold":init_model()}
    for arm in ("random","feedback"):
        m=get(OUT/(arm+"_lock.json"))
        assert m["cold"]==models["cold"]
        models.update(m)
    selections=[{a:get(OUT/f"r{i}-{a}_selection.json") for a in ("random","feedback")} for i in (1,2,3)]
    write(OUT/"feedback_lock.json",dict(models=models,selections=selections,cohorts_sha256=sha(OUT/"public_page_manifest.json"),
          protocol_sha256=sha(OUT/"protocol.json"),machine=env))
    record("all_models_frozen",lock=sha(OUT/"feedback_lock.json"))
    report={}
    for name in ["cold"]+[f"r{i}-{a}" for i in (1,2,3) for a in ("random","feedback")]+[COMPACT]:
        base=name.removesuffix("-lite")
        source=INITIAL if base=="cold" else OUT
        record("measuring",name=name)
        report[name]=measure(name,models[base],source,splits=sets)
        write(OUT/"summary.json",report)
    record("complete",summary_sha256=sha(OUT/"summary.json"))
def lab_link():
    global OUT
    OUT=WORK/"results/ls_iteration"
    OUT.mkdir(exist_ok=True)
    sets=data()
    job=get(WORK/"code/demo.json")
    identity=job.pop("id")
    assert hashlib.sha256(json.dumps(job,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==identity
    assert job["base_model"]=="cold" and job["base_lock"]==LOCK
    assert job["training_pages"]==[p["id"] for p in sets["cold"]]
    pool={p['id']:p for p in sets["pool1"]}
    training=sets["cold"][:]
    for item in job["reviewed"]:
        page=pool[item["id"]]
        assert page["sha256"]==item["sha256"] and item["source"]=="simulated_public_review"
        p=dict(page,blocks=item["blocks"])
        labels=[]
        for b in p["blocks"]:
            a,y,r,d=b["box"]
            assert 0<=a<r<=768 and 0<=y<d<=768 and SINGLE_STEP.fullmatch(b["label"])
            labels.append(f"0 {(a+r)/1536:.8f} {(y+d)/1536:.8f} {(r-a)/768:.8f} {(d-y)/768:.8f}\n")
        (TEMP/"pages/labels"/(p["id"]+".txt")).write_text(''.join(labels),encoding='utf-8')
        training.append(p)
    assert len({p['id'] for p in training})==32
    seed=541099
    old=init_model()
    val=sets['val']
    shutil.copyfile(INITIAL/'public_page_manifest.json',OUT/'public_page_manifest.json')
    write(OUT/'snapshot.json',dict(source=get(WORK/'code/demo.json'),code=sha(__file__),seed=seed,
          train_page_ids=[p["id"] for p in training],val_page_ids=[p["id"] for p in val],test_used=False,machine=hardware()))
    det=calibrate("next",yolo_train("next",training,val,Path(old['det']['path']),8,seed),val)
    ocr=train("next",boxed_rows(training,"gold"),boxed_rows(val,"gold"),Path(old['ocr']['checkpoint']),2,.00002,seed)
    new=dict(det=det,ocr=ocr)
    write(OUT/"model_lock.json",dict(snapshot_sha256=sha(OUT/"snapshot.json"),parent=old,model=new))
    report={}
    for name,m in (("parent",old),("next",new)):
        rows=score_pages(m,val,name+"_val")
        c={k:sum(r[k] for r in rows) for k in ("gt","pred","tp","miss","extra","wrong")}
        report[name]=dict(**c,f1=2*c["tp"]/(c["gt"]+c["pred"]))
    write(OUT/"validation_only.json",report)
    record("complete",review=identity,validation=report)

if __name__=="__main__":
    if MODE=="score":predict_worker(sys.argv[2])
    elif MODE=="audit_ocr":audit_ocr(get(sys.argv[2]))
    elif MODE=="prepare":driver()
    elif MODE=="link":lab_link()
    elif MODE in ("random","feedback"):train_arm(MODE)
    elif MODE=="evaluate":finish()
    else:raise ValueError(MODE)

