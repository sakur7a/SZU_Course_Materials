"""Guard the signed evaluation set at both upload and export."""
import hashlib
from .common import STATE,read

def pixels(rgb):
    page=rgb.convert('RGB')
    return hashlib.sha256(('%dx%d:' % page.size).encode('ascii')+page.tobytes()).hexdigest()

def protected(file_hash,im):
    files=read(STATE/'holdout.json')
    if file_hash in files:return True
    manifest=STATE/'holdout_pixels.json'
    if not manifest.exists():return False # portable legacy runtime has only the byte lock
    mapping=read(manifest)
    if set(mapping)!=set(files):
        raise ValueError('像素保护清单不完整，暂不能导入')
    return pixels(im) in set(mapping.values())
