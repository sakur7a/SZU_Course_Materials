"""Capture the comparison figures and dusk sequence from the native renderer."""
from pathlib import Path
from PIL import Image
from tempfile import TemporaryDirectory
import subprocess
import sys

exe = Path(sys.argv[1]).resolve()
dest = Path(__file__).resolve().parent / 'demo' / 'figures'
dest.mkdir(exist_ok=True)

def render(*args):
    subprocess.run([str(exe), *args], stdout=subprocess.DEVNULL, check=True, timeout=120)

def publish(path, name):
    with Image.open(path) as frame:
        frame.save(dest / (name + '.webp'), quality=93, method=5)

with TemporaryDirectory() as tmp:
    base = Path(tmp)
    render('--gpu-review='+base.as_posix()+'/')
    for name in ('fountain-sunset','fountain-night','detail-0','detail-solid',
                 'bronze-probe','bronze-sky','library-sunset','library-sunset-unshaded'):
        publish(base/(name+'.ppm'), name)
    render('--wenshan-review='+base.as_posix()+'/')
    for name in ('night','no-mirror'):
        publish(base/(name+'.ppm'), 'lake-'+name)
    for i in range(25):
        minutes = 17*60 + i*10
        frame = base/'gate.ppm'
        render('--capture='+str(frame), '--view=138','--no-labels','--size=1200x900',
               f'--time={minutes//60:02}:{minutes%60:02}')
        publish(frame, f'gate-{i}')
