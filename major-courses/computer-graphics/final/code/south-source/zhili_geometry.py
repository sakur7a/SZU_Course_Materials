"""南区夜景的米制局部坐标、几何与材质。运行时只读取项目 SZM1 模型。"""
from pathlib import Path
from math import cos, sin, pi, hypot, sqrt
import struct

import numpy as np

TOOLS = Path(__file__).resolve().parent
if (TOOLS/'site.json').is_file():
    ASSETS = TOOLS.parent/'assets'
    SITE = TOOLS/'site.json'
else:
    BASE = TOOLS.parents[1]
    ASSETS = BASE/'main/end/code/assets'
    SITE = BASE/'main/end/modeling/assets/zhili-complex/source/base/site.json'

# 8 位 sRGB 放在 float 可精确表示的整数范围。第二个面属性保存材质类型与发光强度。
STONE, METAL, GLASS, LIGHT, LEAF, BARK, ROAD, PLASTER, ROOM, CEILING, LOUVER, PAVING = range(12)
def mat(hex_rgb, kind=STONE, power=0.):
    return int(hex_rgb,16),16*kind+power

IVORY=mat('ddd7c4',PLASTER)
PALE=mat('f4eee0',PLASTER)
GRIT=mat('a99f8e')
SAND=mat('d0c7ac',PAVING)
SILVER=mat('a6a6a1',METAL)
IRON=mat('47494c',METAL)
STEEL=mat('6c7170',METAL)
DARK=mat('202329',METAL)
ALUMINUM=mat('b8b6ac',METAL)
GLAZE=mat('293940',GLASS)
MINT=mat('d7f1fd',LIGHT,1.12)
WARM=mat('ffe1a3',LIGHT,1.38)
BULB=mat('ffeed1',LIGHT,1.63)
TUBE=mat('fff6dc',LIGHT,1.82)
UNDER=mat('ead4aa',CEILING,.67)
UP=np.array((0.,1.,0.))


class Frame:
    """平面局部轴 u 沿立面，v 垂直立面。全校坐标 X 为东，Z 为南。"""
    def __init__(self,origin,direction):
        self.o=np.asarray(origin,dtype=float)
        self.u=np.asarray(direction,dtype=float)
        self.u=self.u/np.linalg.norm(self.u)
        self.v=np.array((-self.u[1],self.u[0]))

    @classmethod
    def edge(cls,a,b):
        return cls(a,np.subtract(b,a))

    def ground(self,u,v):
        return self.o+self.u*u+self.v*v

    def p(self,u,v,h):
        x,z=self.ground(u,v)
        return np.array((x,h,z))

    def region(self,u,v):
        return Frame(self.ground(u,v),self.u)


GATE=Frame((192.8939,394.8186),(.745,-.667))
WORLD=Frame((0,0),(1,0))


class Mesh:
    def __init__(self):
        self.triangles=[]
        self.attributes=[]

    def tri(self,a,b,c,material):
        self.triangles.append((a,b,c))
        self.attributes.append(material)

    def quad(self,a,b,c,d,material):
        self.tri(a,b,c,material)
        self.tri(a,c,d,material)

    def save(self,path):
        # 在双精度中检查模型，写出时统一为浮点位置、法线和两项面属性。
        v=np.array(self.triangles,dtype='<f4')
        if not len(v) or len(v)>166666:raise ValueError((path,len(v)))
        n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
        area=np.linalg.norm(n,axis=1)
        if area.min()<1e-9:raise ValueError((path,'empty face',int(np.argmin(area))))
        n/=area[:,None]
        data=np.empty((len(v),3,8),dtype='<f4')
        data[:,:,:3]=v
        data[:,:,3:6]=n[:,None,:]
        data[:,:,6:]=np.asarray(self.attributes)[:,None,:]
        if not np.isfinite(data).all():raise ValueError(path)
        with path.open('wb') as f:
            f.write(struct.pack('<4sI',b'SZM1',len(v)*3))
            data.tofile(f)
        return len(v)


class Parts:
    def __init__(self,mesh,frame=WORLD):
        self.mesh=mesh
        self.f=frame

    def box(self,x,z,w,d,lo,hi,m):
        if w<=0 or d<=0 or hi<=lo:raise ValueError((x,z,w,d,lo,hi))
        p=self.f.p
        a,b,c,e=[p(x+i*w/2,z+j*d/2,lo) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
        if self.f.u[0]*self.f.v[1]<self.f.u[1]*self.f.v[0]:
            a,b,c,e=e,c,b,a
        up=UP*(hi-lo)
        self.mesh.quad(a,b,c,e,m)
        self.mesh.quad(a+up,e+up,c+up,b+up,m)
        for q,r in ((a,b),(b,c),(c,e),(e,a)):self.mesh.quad(q,q+up,r+up,r,m)

    def band(self,a,b,v0,v1,lo,hi,m):
        if b-a>.001 and v1-v0>.001:self.box((a+b)*.5,(v0+v1)*.5,b-a,v1-v0,lo,hi,m)

    def top(self,x,z,w,d,h,m=IVORY):
        p=self.f.p
        self.mesh.quad(p(x-w*.5,z-d*.5,h),p(x-w*.5,z+d*.5,h),p(x+w*.5,z+d*.5,h),p(x+w*.5,z-d*.5,h),m)

    def post(self,x,z,r,lo,hi,material,sides=12,r2=None):
        if r2 is None:r2=r
        bottom,top=self.f.p(x,z,lo),self.f.p(x,z,hi)
        ring=[np.array((cos(k*2*pi/sides),0,sin(k*2*pi/sides))) for k in range(sides)]
        for i,a in enumerate(ring):
            b=ring[(i+1)%sides]
            self.mesh.quad(bottom+a*r,top+a*r2,top+b*r2,bottom+b*r,material)
            self.mesh.tri(top,top+b*r2,top+a*r2,material)
            self.mesh.tri(bottom,bottom+a*r,bottom+b*r,material)

    def beam(self,a,b,width,height,material):
        # 封闭斜梁，两个端面保持竖直，便于阶梯灯带和扶手在休息平台处相接。
        x,z,y=a
        X,Z,Y=b
        l=hypot(X-x,Z-z)
        dx,dz=-(Z-z)/l*width*.5,(X-x)/l*width*.5
        p=self.f.p
        u,v,w,t=p(x-dx,z-dz,y),p(X-dx,Z-dz,Y),p(X+dx,Z+dz,Y),p(x+dx,z+dz,y)
        up=UP*height
        self.mesh.quad(u,v,w,t,material)
        self.mesh.quad(t+up,w+up,v+up,u+up,material)
        for q,r in ((u,v),(v,w),(w,t),(t,u)):self.mesh.quad(q,q+up,r+up,r,material)


class District:
    def __init__(self):
        self.groups={}
        self.sites=[]
        self.walk=Mesh()
        self.metrics={}
        self.profile=None

    def parts(self,name,frame=WORLD):
        return Parts(self.groups.setdefault(name,Mesh()),frame)

    def floor(self,f,u,v,w,d,y):
        Parts(self.walk,f).top(u,v,w,d,y)

    def light(self,f,u,v,h,r):
        self.sites.append(('L',*f.p(u,v,h),r))

    def obstruction(self,f,u,v,h,r):
        self.sites.append(('B',*f.p(u,v,h),r))

    def write(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        report={}
        for name,m in self.groups.items():
            report[name]=m.save(folder/(name+'.mesh'))
        self.walk.save(folder/'walk.mesh')
        (folder/'storey.tsv').write_text('%.5f %.5f %.5f\n'%self.profile,encoding='ascii')
        (folder/'layers.tsv').write_text(''.join(f'{name} {n}\n'for name,n in report.items()),encoding='ascii')
        (folder/'sites.tsv').write_text(''.join('%s %.5f %.5f %.5f %.4f\n'%site for site in self.sites),encoding='ascii')
        print('triangles',sum(report.values()),report)
        print('light samples',sum(t[0]=='L'for t in self.sites),'support faces',len(self.walk.triangles))
        return report
