"""Render aligned square views for the WebGL panorama viewer. Requires Pillow."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from PIL import Image
import math
import subprocess
import sys

exe = Path(sys.argv[1]).resolve()
dest = Path(__file__).resolve().parent / 'demo' / 'views'
dest.mkdir(parents=True, exist_ok=True)
# id, eye x/y/z, initial azimuth, day preset
sites = [(129,-111.15,20.17,25.65,73.0725,'sunset'),
         (135,-299,11.16,259.25,-148.56,'day'),
         (138,230.18,3.85,402.93,-164.3,'day'),
         (137,174.18,4.03,428.16,6.49,'day'),
         (136,172.64,3.951,431.73,-13.37,'day')]

def render(job):
    (view,x,y,z,yaw,preset),night,face = job
    size = 2048 if face==0 and view==137 else 1280 if face<4 else 960
    name = f'{view}-{night}-{face}'
    angle = math.radians(yaw + 90*(face%4 if face<4 else 0))
    dx,dy,dz = 100*math.cos(angle),0.,100*math.sin(angle)
    if face>3:
        dx,dz,dy = dx*.001,dz*.001,100 if face==4 else -100
    camera = ','.join(map(str,[x,y,z,x+dx,y+dy,z+dz]))
    with TemporaryDirectory() as tmp:
        frame = Path(tmp)/'frame.ppm'
        subprocess.run([str(exe),'--capture='+str(frame),'--no-labels',f'--view={view}',
                        '--light='+('night' if night else preset),'--fov=90','--camera='+camera,
                        f'--size={size}x{size}'],check=True,stdout=subprocess.DEVNULL,timeout=100)
        with Image.open(frame) as im:
            im.save(dest/(name+'.webp'),quality=91,method=4)
    print(name,flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(render,[(s,n,f) for f in range(6) for s in sites for n in (0,1)]))
