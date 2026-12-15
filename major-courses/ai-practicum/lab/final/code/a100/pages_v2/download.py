from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
import hashlib,zipfile
api=KaggleApi();api.authenticate()
api.dataset_download_files("cutedeadu/hme100k",path=".",quiet=False,unzip=False)
f=Path('hme100k.zip')
print(f.stat().st_size)
with zipfile.ZipFile(f) as z:
 print(len(z.namelist()),z.namelist()[:3])
 assert hashlib.sha256(z.read('train.txt')).digest()==hashlib.sha256(Path('../data/train.txt').read_bytes()).digest()
