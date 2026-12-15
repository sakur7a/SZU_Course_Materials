"""校内草坪、路灯、步行桥下补光和沿廊棕榈。使用与运行时同一高程网格。"""
from math import pi, sin, cos, sqrt
from random import Random
from pathlib import Path
import struct
import numpy as np
from zhili_geometry import (ASSETS, WORLD, GATE, UP, Frame, mat, PALE, IVORY, SAND, STEEL, SILVER,
    ALUMINUM, LIGHT, ROOM, METAL, CEILING, PAVING, IRON, DARK, BULB, LEAF, BARK, GLASS, TUBE)


def terrain():
    grids=[]
    def patch(f):
        nx,nz,x0,x1,z0,z1=struct.unpack('<2I4f',f.read(24))
        grid=np.frombuffer(f.read(nx*nz*4),dtype='<f4').reshape(nz,nx).astype(float)
        grids.append((x0,x1,z0,z1,grid))
    with (ASSETS/'campus-heights.bin').open('rb')as f:patch(f)
    with (ASSETS/'campus-terrain-patches.bin').open('rb')as f:
        tag,n=struct.unpack('<4sI',f.read(8))
        assert tag==b'SZP1'
        for _ in range(n):patch(f)
    for row in (ASSETS/'modeling/interior-roads/grades.tsv').read_text().splitlines()[1:]:
        if not row.strip():continue
        k,i,j,x,z,old,new=row.split()
        grids[int(k)][-1][int(j),int(i)]=float(new)
    def lookup(x,z):
        for x0,x1,z0,z1,values in grids[1:]+grids[:1]:
            if x0<=x<=x1 and z0<=z<=z1:
                nz,nx=values.shape
                u,v=(x-x0)*(nx-1)/(x1-x0),(z-z0)*(nz-1)/(z1-z0)
                i,j=min(int(u),nx-2),min(int(v),nz-2)
                a,b=u-i,v-j
                p,q=values[j,i:i+2]
                r,s=values[j+1,i:i+2]
                return (1-b)*p+(b-a)*r+a*s if b>=a else (1-a)*p+b*s+(a-b)*q
        raise ValueError((x,z))
    return lookup


def palm(site,x,z,h,span,seed,y):
    """弧形叶轴、独立羽片和叶鞘，外圈老叶下垂，向上的新叶较短。"""
    g=site.parts('palm-west' if z<435 else 'palm-court',WORLD.region(x,z))
    trunk=mat('8c7b63',BARK)
    shaft=mat('6b6746',BARK)
    matset=[mat(c,LEAF)for c in ['44612d','50703a','39572e','5b7638','405625','597742']]
    rng=Random(9847+seed)
    site.obstruction(g.f,0,0,y,.81 if h>4.1 else .58)
    size=max(.48,min(h/5.,1.08))
    g.post(0,0,.247*size,y-.095,y+.52,trunk,10,.178*size)
    g.post(0,0,.178*size,y+.49,y+h-.42,trunk,10,.137*size)
    for i in range(1,int(h/.46)-1):
        off=.42*i
        g.post(0,0,.181*size,y+off,y+off+.042,shaft,9,.163*size)
    g.post(0,0,.136*size,y+h-.52,y+h+.25,shaft,10,.236*size)
    crown=g.f.p(0,0,y+h)
    for layer in range(15):
        a=layer*2.39996+.38*seed+rng.uniform(-.15,.15)
        d=np.array([cos(a),0.,sin(a)])
        side=np.array([-sin(a),0.,cos(a)])
        age=layer/14.
        length=span*(.43+.67*age**.67)*rng.uniform(.83,1.12)
        lift=span*(.94-.38*age)*rng.uniform(.76,1.05)
        fall=span*(.49+.96*age)*rng.uniform(.85,1.09)
        wind=rng.uniform(-.23,.23)
        def shaft_point(t):
            return crown+d*length*t+UP*(lift*t*1.64-fall*t*t+.17-.29*age)+side*(wind*t*t)
        shade=rng.choice(matset)
        for k in range(9):
            t=k/9
            a,b=shaft_point(t),shaft_point(t+1/9)
            v=side*(.054-.038*t)*size
            g.mesh.quad(a-v,a+v,b+v,b-v,shade)
        for way in (-1.,1.):
            for k in range(15):
                t=.07+(k+rng.uniform(-.1,.12))*.057
                a=shaft_point(t)
                b=shaft_point(t+.067)
                reach=span*(.077+.120*sin(pi*t)**.72)*rng.uniform(.80,1.2)
                tip=shaft_point(t+.137)+reach*(side*way-UP*(.57+age*.39))
                ridge=.59*a+.41*tip+UP*.064*size
                g.mesh.tri(a,b,ridge,shade)
                g.mesh.tri(b,tip,ridge,shade)
                g.mesh.tri(tip,a,ridge,rng.choice(matset))
    site.metrics['palms']=site.metrics.get('palms',0)+1


def shrubs(site,x,z,r,h,seed,ground):
    """圆形灌木由不规则多圈枝叶和末端叶片构成，枝条入土。"""
    rng=Random(seed)
    patch=site.parts('planting')
    colors=[mat(t,LEAF) for t in ['536d2b','46632a','3c5729','70863c','314b22','647f34']]
    for i in range(10):
        a=rng.uniform(0,2*pi)
        reach=r*rng.random()**.76
        xx=x+reach*cos(a)
        zz=z+reach*sin(a)
        yy=ground+h*(.29+.21*rng.random()+.4*(1-reach/r))
        rad=r*(.25+.13*rng.random())
        center=np.array([xx,yy,zz])
        low=np.array([xx,ground-.32,zz])
        top=center+UP*h*.39
        rings=[]
        for dy,radius in [(-.14,.83),(.06,1.),(.27,.72)]:
            row=[]
            for j in range(9):
                angle=a+2*j*pi/9+dy*.64
                scale=radius*rad*rng.uniform(.89,1.08)
                row.append(center+np.array([scale*cos(angle),h*(dy+rng.uniform(-.06,.06)),scale*sin(angle)]))
            rings.append(row)
        for j in range(9):
            k=(j+1)%9
            patch.mesh.tri(low,rings[0][j],rings[0][k],colors[4])
            for j0,j1 in zip(rings,rings[1:]):
                patch.mesh.quad(j0[j],j1[j],j1[k],j0[k],rng.choice(colors[:3]))
            patch.mesh.tri(top,rings[-1][k],rings[-1][j],rng.choice(colors))
            for v in rings[1:]:
                b=v[j]
                unit=(b-center)/np.linalg.norm(b-center)
                tip=b+unit*rng.uniform(.12,.21)+UP*rng.uniform(.05,.18)
                dx=np.array([-unit[2],0.,unit[0]])*rng.uniform(.04,.094)
                patch.mesh.tri(b-dx,tip,b+dx,rng.choice(colors))


def gardens(site,height):
    # 近楼台阶两侧留出入口和透视缝，不在门前通行线上放树干。
    points=[(258.2,406.4,6.72,3.74),(264.4,414.7,6.11,3.52),
            (269.5,422.4,5.95,3.61),(276.4,428.9,6.17,3.71),
            (283.2,435.6,5.78,3.66),(286.6,438.1,5.86,3.48),
            (302.7,429.4,6.02,3.71),(295.5,436.05,5.98,3.8),
            (296.2,441.02,6.42,3.32),(299.65,442.02,3.57,3.09),
            (310.62,464.87,4.58,3.42),(313.85,469.0,4.33,3.93),
            (319.49,477.,4.10,3.38),(324.4,483.18,4.08,3.51),
            (315.63,474.,3.17,3.1),(302.65,421.,5.64,3.38)]
    for k,(x,z,h,span) in enumerate(points):palm(site,x,z,h,span,k,height(x,z))
    for j,(x,z,r,h) in enumerate([(261,409,2.1,.76),(282.6,435,2.6,.81),
        (299.7,442.68,2.45,1.1),(310,464,2.79,1.35),(312,467,3.2,1.58),
        (315.22,469.6,3.17,1.73),(319.5,478,3.42,1.36),(320.2,480.,2.76,1.51),
        (297.6,438.8,2.5,1.23),(298.6,441.1,2.23,.84),(272.3,426.,2.36,1.1)]):
        shrubs(site,x,z,r,h,120+j,height(x,z))
    # 校门后原本无遮挡的空地添加有高低变化的乔木。使用全校同一套树冠实例和碰撞。
    for u,v,size in [(-26,-5.9,1.24),(-21.55,-11.65,1.29),(-17.18,-12.6,1.34),
        (-12,-12.9,1.4),(-8,-10.8,1.38),(-6.8,-11.5,1.15),(6.29,-11.35,1.37),(11.,-11.9,1.38),
        (15.,-12.94,1.44),(19.,-11.4,1.15),(24.8,-7.35,1.09),(26.6,-4.1,1.13),(29.75,4.87,1.33),
        (32.,9.8,1.65),(27.34,10.85,1.33),(34.,4.3,1.55)]:
        x,z=GATE.ground(u,v)
        site.sites.append(('T',x,height(x,z),z,size))
    # 门外侧树冠受暖色衍射光，位置仍在原有校界铺装以内。
    for u,v in [(-22,1),(22.48,2.36),(24.5,9.17)]:
        x,z=GATE.ground(u,v)
        shrubs(site,x,z,2.0,1.,round(z),height(x,z))
        if u<24.:site.light(GATE,u,v,6.96,10.99)
    # 步道边的方形地脚灯，前侧小圆孔与灯脚相接。
    b=site.parts('garden-lamps')
    light=site.parts('lamps')
    for i,(x,z) in enumerate([(203.6,419.21),(213.5,418.24),(222.84,429.1),(230.3,437.4),
                              (237.61,445.02),(245.3,453.56),(252.2,461.81),
                              (289.1,439.42),(299.71,447.21),(303.,454.6),(316.,475.3),
                              (190.54,436.29),(194.4,441.8),(201.87,449.3),(210.33,457.69)]):
        y=height(x,z)
        b.box(x,z,.32,.33,y-.06,y+.417,mat('acaa91'))
        b.box(x,z,.335,.344,y+.38,y+.431,IRON)
        b.box(x-.165,z,.023,.195,y+.091,y+.303,DARK)
        light.box(x-.18,z,.009,.117,y+.134,y+.246,mat('fff5ca',LIGHT,.77 if i%3 else .23))
        site.obstruction(WORLD,x,z,y,.42)
        if i%3:site.light(WORLD,x-.191,z,y+.30,3.25)
    return points


def promenade(site):
    # 用现有连桥斜顶的近边布置窄条灯，桥的坡度、原始桥面和接头不变。
    b=site.parts('bridge-light')
    points=[(214.09,377.40,11.43),(218.8,380.43,11.16),(232.06,385.51,10.74),(251.29,405.98,9.18)]
    for (x,z,h),(xx,zz,hh) in zip(points,points[1:]):
        b.beam((x,z,h-.095),(xx,zz,hh-.095),.135,.089,mat('fff2d9',LIGHT,1.12))
        b.beam((x,z,h-3.57),(xx,zz,hh-3.59),.154,.158,mat('e3dbc2',CEILING,.496))
    for i in range(8):
        t=(i+.22)/8.
        x=214.+(251.-214)*t
        z=377.6+(406.-377.6)*t-(1-abs(.5-t)*2)*2.9
        h=11.38-2.1*t
        b.box(x,z,.27,.24,h-3.76,h-3.49,mat('fff2ce',LIGHT,1.45))
        site.light(WORLD,x,z,h-3.78,8.0)
    # 补充致艺楼下架空空间的入口光、廊道侧墙和灯下立柱。
    f=Frame.edge((257.94,374.9),(293.5,414.6))
    p=site.parts('forecourt-east',f)
    lamps=site.parts('lamps',f)
    for i in range(11):
        x=1.53+4.91*i
        p.box(x,.27,.35,.61,2.41,6.885,mat('ddd2b6',CEILING,.48))
        lamps.box(x,.584,.20,.055,3.42,5.79,mat('fff3ce',LIGHT,1.26))
        if i%2==0:site.light(f,x,1.09,5.9,9.1)
        p.box(x+1.87,.084,2.82,.25,2.69,6.38,mat('ffe4a1',ROOM,.43 if i in (2,5,9) else .016))
    # 台阶前软景与草坪行人导向牌，背面也有边框。 
    f=Frame((250.12,435.61),(.18,.984))
    q=site.parts('garden-sign',f)
    for x in (-.48,.48):q.post(x,0,.055,1.96,4.7,STEEL,8)
    for j in range(3):
        y=3.55+j*.43
        q.box(.16,0,1.8,.095,y,y+.356,mat('345848',METAL))
        for i in range(2):
            q.box(-.025,.057,.92,.016,y+.122+i*.117,y+.166+i*.117,mat('dfdfb8',CEILING,.22))
        q.box(.77,.056,.24,.03,y+.18,y+.212,IVORY)
        q.beam((.82,.061,y+.254),(.925,.061,y+.183),.03,.035,IVORY)
        q.beam((.82,.061,y+.117),(.925,.061,y+.183),.03,.035,IVORY)
    site.obstruction(f,0,0,2.1,1.65)


def build(site):
    height=terrain()
    gardens(site,height)
    promenade(site)
