"""Restore the process's assigned physical card after each Ultralytics device selection."""
import sys,os,runpy
from pathlib import Path
D=Path(__file__).resolve().parent
gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
assert gpu in {'4','5','6','7'}
os.environ['WORKSHEET_GPU']=gpu
sys.path.insert(0,str(D.parent/'code'))
import trial as t
t.ENV_PY=D/'paddle-bound'
import torch
torch.cuda.init()
assert torch.cuda.device_count()==1
from ultralytics.utils import torch_utils
from functools import wraps
fn=torch_utils.select_device
@wraps(fn)
def select(*args,**kw):
    try:return fn(*args,**kw)
    finally:os.environ['CUDA_VISIBLE_DEVICES']=gpu
for name,m in tuple(sys.modules.items()):
    if name.startswith('ultralytics') and vars(m).get('select_device') is fn:
        setattr(m,'select_device',select)
script=sys.argv[1];sys.argv=sys.argv[1:]
runpy.run_path(script,run_name="__main__")
