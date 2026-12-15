"""Explicit one-to-one localization/OCR metrics shared by replay and evaluation."""
import re
import numpy as np


def normalize(text):
    return re.sub(r'\s+', '', str(text).translate(str.maketrans({'×':'*','∗':'*','÷':'/','−':'-','（':'(', '）':')','。':'.'})))


def iou(a, b):
    area = lambda r: max(0, r[2]-r[0])*max(0, r[3]-r[1])
    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inter/max(area(a)+area(b)-inter, 1e-12)


def match(gt, pred, threshold=0.5):
    """Greedy confidence order, best remaining IoU. Matching does not consult text."""
    remaining, pairs = set(range(len(gt))), []
    for j in sorted(range(len(pred)), key=lambda j: (-pred[j].get('score', 0), j)):
        best = max(sorted(remaining), key=lambda i: iou(gt[i]['xyxy'], pred[j]['xyxy']), default=None)
        if best is not None and iou(gt[best]['xyxy'], pred[j]['xyxy']) >= threshold:
            remaining.remove(best)
            pairs.append((best, j))
    return pairs, remaining, set(range(len(pred)))-{j for _, j in pairs}


def errors(gt, pred, threshold=0.5):
    pairs, missing, extra = match(gt, pred, threshold)
    wrong = [(i,j) for i,j in pairs if normalize(gt[i]['text']) and normalize(gt[i]['text']) != normalize(pred[j].get('text',''))]
    types = []
    if missing: types.append('missed')
    if extra: types.append('false_positive')
    if wrong: types.append('recognition')
    return {'types': types, 'missed': len(missing), 'false_positive': len(extra), 'recognition': len(wrong)}


def edit_distance(a, b):
    prev = list(range(len(b)+1))
    for i, c in enumerate(a, 1):
        cur = [i]
        for j, d in enumerate(b, 1):
            cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(c!=d)))
        prev = cur
    return prev[-1]


def summarize(pages, threshold=0.5):
    ng = npred = detected = tp = mistakes = chars = exact = crops = failures = 0
    distribution = dict.fromkeys(['missed','false_positive','recognition'], 0)
    for page in pages:
        gt, pred = page['gt'], page.get('predictions', [])
        ng += len(gt)
        pairs, _, _ = match(gt, pred, threshold)
        # Blank transcriptions are detection targets but do not define OCR ground truth.
        # Ignore predictions matched to these regions in the end-to-end text precision.
        ignored=sum(not normalize(gt[i]['text']) for i,j in pairs)
        npred += len(pred)-ignored
        detected += len(pairs)
        failures += bool(page.get('failure'))
        e = errors(gt, pred, threshold)
        for k in distribution: distribution[k] += e[k]
        for i, j in pairs:
            if normalize(gt[i]['text']) and normalize(gt[i]['text']) == normalize(pred[j].get('text','')):
                tp += 1
        for item in page.get('oracle_crops', []):
            text, output = normalize(item['ground_truth']), normalize(item.get('prediction', ''))
            if text:
                crops += 1; chars += len(text); exact += text == output
                mistakes += edit_distance(text, output)
    text_gt = sum(bool(normalize(g['text'])) for page in pages for g in page['gt'])
    precision = tp/npred if npred else 0
    recall = tp/text_gt if text_gt else 0
    return {'pages':len(pages), 'failed_pages':failures, 'gt_boxes':ng, 'predicted_boxes':npred,
            'matched_boxes':detected, 'e2e_precision':precision, 'e2e_recall':recall,
            'e2e_f1':2*precision*recall/max(precision+recall,1e-12),
            'ocr_crops':crops, 'ocr_accuracy':exact/crops if crops else 0,
            'cer':mistakes/chars if chars else 0, 'error_distribution':distribution}
