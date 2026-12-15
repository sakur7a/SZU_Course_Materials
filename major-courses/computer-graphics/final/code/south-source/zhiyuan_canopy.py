"""致远门内侧与白石路平行的钢格棚架、发光柱、步道和弯道标线。"""
from math import cos, sin, pi
from zhiyuan_approach import build as markings
import numpy as np
from zhili_geometry import (ASSETS, GATE, WORLD, Frame, Parts, mat, IVORY, PALE, GRIT, SAND,
    METAL, GLASS, LIGHT, ROAD, PAVING, ROOM, IRON, STEEL, ALUMINUM, DARK, SILVER, TUBE,
    GLAZE, BULB, WARM, MINT, STONE, PLASTER, CEILING)

DARK_TOP=mat('292a2a',METAL)
WHITE_RIM=mat('ece8dd',CEILING,.50)
GRID=mat('d6d6cf',CEILING,.33)
FROST=mat('f3f0d8',LIGHT,2.5)
WINTER=mat('cbd7d3',PAVING)
CAR=mat('ecebe3',PLASTER,.51)


def shelter(site):
    # 门前原有石材铺装中心和轴线保持不变。结构柱成组布置，保留中部道路和原岗亭。
    b=site.parts('canopy',GATE)
    c=site.parts('posts',GATE)
    lamp=site.parts('lamps',GATE)
    left,right=-19.35,19.35
    back,front=-5.65,9.35
    bottom,top=9.89,10.58
    center=(front+back)/2
    pitch=(right-left)/24
    # 细分实心深灰屋面，露出纵横受光钢梁，白色镶边包住四个侧面。
    b.box(0,center,38.7,15,top-.19,top,DARK_TOP)
    for v in (back,front):
        b.box(0,v,38.84,.16,bottom-.02,top+.045,DARK_TOP)
        b.box(0,v,38.86,.34,bottom-.09,bottom+.014,WHITE_RIM)
        lamp.box(0,v,38.58,.054,bottom-.116,bottom-.088,mat('fff6dc',LIGHT,.63))
    for u in (left,right):
        b.box(u,center,.17,15,bottom,top+.045,DARK_TOP)
        b.box(u,center,.34,15,bottom-.09,bottom+.014,WHITE_RIM)
    for i in range(1,24):
        u=left+i*pitch
        b.box(u,center,.062,14.86,10.026,top-.18,IRON)
        b.box(u,center,.14,14.92,9.985,10.043,GRID)
    for i,v in enumerate(np.linspace(back+2.5,front-2.5,5)):
        b.box(0,v,38.57,.096,9.947,10.376,IRON)
        b.box(0,v,38.62,.19,9.882,9.953,GRID)
    positions=[]
    for sign in (-1.,1.):
        for i,u in enumerate([4.93,8.01,11.32,14.58]):
            for j,v in enumerate([-3.16,1.82,6.84]):
                if sign>0 and i==2 and j==0:continue
                # 两列留缝，柱脚避开既有步道。不同朝向都能看到实体灯罩和钢柱截面。
                x=sign*u
                positions.append((x,v))
                c.post(x,v,.212,2.06,2.24,STEEL)
                c.post(x,v,.151,2.22,3.06,IRON)
                c.post(x,v,.12,3.,9.932,STEEL,14)
                c.post(x,v,.186,9.737,9.922,IRON)
                c.post(x,v,.242,9.84,9.901,ALUMINUM)
                c.post(x,v,.163,3.015,3.133,ALUMINUM)
                c.post(x,v,.151,5.879,6.004,STEEL)
                # 四片磨砂罩在金属骨架内。低处挡板不发光。
                for dx,dy in [(0,.134),(0,-.134),(.134,0),(-.134,0)]:
                    lamp.box(x+dx,v+dy,.055 if dx else .162,.055 if dy else .162,3.13,5.89,FROST)
                site.obstruction(GATE,x,v,2.08,.59)
                site.light(GATE,x,v,4.74,7.33)
    site.metrics.update(roof_span=[38.7,15.],roof_top=top,gate_columns=len(positions))
    # 边廊灯下的两条收边和铺装接缝。
    for sign in [-1,1]:
        for u in (4.42,15.57):
            b.box(sign*u,1.7,.065,14.14,2.125,2.149,GRIT)
        for v in (-4.1,-1.1,1.9,4.9,7.9):
            b.box(sign*10.28,v,12.27,.035,2.125,2.149,GRIT)
        b.box(sign*10.6,9.48,11.7,.29,2.066,2.171,WINTER)
        # 外侧地面抬高一小段，连接原门廊的铺装。
        b.box(sign*17.53,1.7,1.66,15.48,1.89,2.14,SAND)
        site.floor(GATE,sign*17.53,1.7,1.66,15.48,2.14)
        for u in (6.38,13.33):
            site.light(GATE,sign*u,2.5,9.22,11.75)
            lamp.box(sign*u,2.5,1.,.26,9.81,9.86,BULB)
    for u in (-8.25,0,8.25):
        site.light(GATE,u,8.35,8.89,13.3)
        lamp.box(u,8.35,.88,.17,9.84,9.89,BULB)
    # 原入口另一侧的两间小型浅色玻璃亭与檐口。
    for u,v in [(-10.32,-.94),(-5.74,-.84)]:
        w=2.5 if u<-8 else 1.85
        c.box(u,v,w,2.61,2.095,2.86,WINTER)
        c.box(u,v,w-.10,2.51,2.86,4.68,GLAZE)
        c.box(u,v,w+.22,2.94,4.67,4.954,IVORY)
        c.box(u,v,w+.29,3.,4.956,5.035,ALUMINUM)
        for a in (-.46,0,.46):
            for s in [-1,1]:
                c.box(u+w*a,v+s*1.26,.075,.071,2.816,4.685,SILVER)
        for dv in (-1.27,0,1.27):
            for s in (-1.,1.):
                c.box(u+w*.478*s,v+dv,.074,.088,2.817,4.685,SILVER)
        for h in (2.86,4.34):
            c.box(u,v,w+.021,2.59,h,h+.046,ALUMINUM)
        lamp.box(u,v+1.29,w-.24,.032,4.59,4.64,mat('fff0c7',LIGHT,.91))
        for side in (-1.,1.):site.obstruction(GATE,u+side*.51,v,2.12,2.83)
    # 照片中的边侧路灯和体育场灯杆。
    for u,v in [(21.4,-1.9),(-20.7,2.6),(-32.2,8.4),(24.5,9.17)]:
        c.post(u,v,.10,1.86,7.15,IRON,10,.065)
        c.box(u,v,.58,.32,7.13,7.31,DARK)
        lamp.box(u,v,.52,.28,7.075,7.13,BULB)
        site.light(GATE,u,v,7.04,12.36)
        site.obstruction(GATE,u,v,2.0,.60)
    c.post(20.65,-8.8,.15,1.85,11.6,STEEL,12,.081)
    c.box(20.65,-8.8,1.86,.25,11.53,11.59,IRON)
    for u in (-.62,0,.62):
        c.box(20.65+u,-8.8,.48,.27,11.55,11.91,STEEL)
        lamp.box(20.65+u,-8.64,.40,.07,11.6,11.87,TUBE)
    site.light(GATE,20.65,-8.6,11.45,15.8)
    site.obstruction(GATE,20.65,-8.8,2.05,.60)


def campus_car(site):
    # 校内停靠的小型白色两厢车，腰线和车窗由不同截面构成。
    f=Frame(GATE.ground(1.47,-.84),-.912*GATE.u-.411*GATE.v)
    body=site.parts('forecourt',f)
    dark=mat('1c1f22',METAL)
    glass=mat('24313b',GLASS)
    shell=[(-2.15,.64,.80,.86),(-1.88,.83,1.02,1.16),(-1.36,.91,1.10,1.51),
           (-.82,.93,1.10,1.61),(.56,.93,1.04,1.57),(1.31,.87,.91,1.04),
           (1.92,.85,.82,.92),(2.17,.72,.69,.74)]
    def profile(z,w,h,peak):
        return [f.p(x,z,v+2.125) for x,v in [(-w*.90,.28),(-w,.51),(-w,h-.10),(-w*.91,h),
                (-w*.73,peak-.043),(0,peak),(w*.73,peak-.043),(w*.91,h),(w,h-.10),(w,.51),(w*.9,.28)]]
    rings=[profile(*t) for t in shell]
    for j,(r,s) in enumerate(zip(rings,rings[1:])):
        for i in range(11):
            k=(i+1)%11
            window=(i in (3,6) and j in (1,2,3,4)) or (i in (4,5)and j in (1,4))
            body.mesh.quad(r[i],r[k],s[k],s[i],glass if window else CAR if i!=10 else dark)
    for ring in [rings[0],rings[-1]]:
        for i in range(1,len(ring)-1):body.mesh.tri(ring[0],ring[i],ring[i+1],CAR)
    for side in (-1,1):
        body.box(.83*side,-.34,.11,.118,3.11,3.704,dark)
        body.box(1.012*side,.73,.153,.223,3.14,3.25,CAR)
        body.box(.57*side,-2.154,.34,.018,2.72,2.85,mat('dc2e26',LIGHT,.98))
        body.box(.57*side,2.18,.29,.018,2.67,2.79,BULB)
        for z in (-.96,.25):body.box(.924*side,z,.038,.149,3.016,3.046,STEEL)
        for z in (-1.36,1.38):
            for depth,r,m in [(.91,.334,dark),(.937,.222,SILVER),(.944,.150,STEEL),(.952,.047,ALUMINUM)]:
                xx=side*depth
                center=f.p(xx,z,2.455)
                for j in range(18):
                    a=j*pi/9;c=(j+1)*pi/9
                    v=f.p(xx,z+r*cos(a),2.455+r*sin(a))
                    w=f.p(xx,z+r*cos(c),2.455+r*sin(c))
                    body.mesh.tri(center,v,w,m)
                    if depth==.91:
                        d=f.p(-side*.19,0,0)-f.p(0,0,0)
                        body.mesh.quad(v,w,w+d,v+d,m)
    # 两侧侧窗的分缝、反光镜和门板腰线；尾部灯组和无编号的车牌凹槽。
    for side in (-1.,1.):
        for x,z,a,p in [(.927,-.45,.89,-1.29),(.932,-.36,.919,.46),(.91,.51,.853,1.16)]:
            body.beam((side*x,z,3.085),(side*a,p,3.057),.026,.024,SILVER)
        body.beam((.936*side,-.33,2.514),(.949*side,-.345,3.116),.012,.018,STEEL)
        body.beam((.923*side,.65,3.121),(.746*side,.57,3.646),.068,.06,dark)
        body.beam((.911*side,-.34,3.136),(.729*side,-.287,3.694),.069,.048,dark)
        body.box(side*.914,-.016,.047,2.274,2.42,2.481,STEEL)
        body.box(side*.675,-2.133,.110,.067,2.801,2.915,mat('d45535',LIGHT,.88))
        body.box(side*.554,-2.169,.21,.018,2.761,2.797,mat('ffb275',LIGHT,.67))
    body.box(0,-2.164,.543,.028,2.627,2.779,mat('335980',METAL))
    body.box(0,-2.162,1.164,.041,2.487,2.539,dark)
    body.box(0,-2.125,1.526,.064,2.528,2.562,SILVER)
    body.box(0,-2.161,.089,.035,2.835,2.909,ALUMINUM)
    body.box(0,2.195,1.04,.041,2.49,2.63,dark)
    for v in (-1.4,0,1.4):site.obstruction(f,0,v,2.1,3.4)


def cycles_and_rails(site):
    """亭旁停车架、轮圈、车架和靠廊短栏。中心车道保持畅通。"""
    steel=mat('a5a8a8',METAL)
    rubber=mat('19191b',METAL)
    white=mat('d6dad0',METAL)
    warning=mat('ff3420',LIGHT,1.18)
    b=site.parts('gate-furniture',GATE)
    for x,z,n,delta in [(-7.63,3.86,2,1),(7.12,-2.2,4,-1),(13.75,4.01,2,-1)]:
        for i in range(n):
            u,v=x+delta*i*.51,z+i*.10
            f=Frame(GATE.ground(u,v),GATE.v+(.19-.05*i)*GATE.u)
            cycle=Parts(b.mesh,f)
            color=(mat('e09b38',METAL),mat('508e99',METAL),steel,mat('d56140',METAL))[i]
            h=2.134
            for c in (-.534,.52):
                # 双层轮圈，两侧轮胎与内圈收边；辐条采用相对轮心的平面薄片。
                step=pi/12
                for j in range(24):
                    a0,a1=j*step,(j+1)*step
                    def spoke(a,r,y):
                        return f.p(c+r*cos(a),y,h+.324+r*sin(a))
                    for r,s,t,m in [(.323,.293,.022,rubber),(.293,.273,.017,white)]:
                        for y in (-t,t):
                            b.mesh.quad(spoke(a0,r,y),spoke(a1,r,y),spoke(a1,s,y),spoke(a0,s,y),m)
                        b.mesh.quad(spoke(a0,r,-t),spoke(a0,r,t),spoke(a1,r,t),spoke(a1,r,-t),m)
                    if j%2==0:b.mesh.tri(f.p(c,0,h+.324),spoke(a0-.015,.276,0),spoke(a0+.015,.276,0),steel)
            for a,q in [((-.534,.324),(-.153,.718)),((-.534,.324),(-.052,.259)),
                        ((-.052,.259),(-.181,.848)),((-.052,.259),(.326,.682)),
                        ((-.167,.678),(.331,.719)),((.52,.324),(.298,.835)),
                        ((.298,.835),(.359,.976))]:
                cycle.beam((a[0],0,h+a[1]),(q[0],0,h+q[1]),.042,.034,color)
            cycle.box(.365,0,.032,.525,h+.956,h+.987,steel)
            cycle.box(-.188,0,.246,.16,h+.838,h+.895,rubber)
            cycle.box(-.54,0,.066,.05,h+.696,h+.739,warning)
            cycle.box(.58,0,.25,.335,h+.774,h+.805,rubber)
            for side in (-1,1):
                cycle.box(.58,side*.16,.244,.018,h+.78,h+.919,rubber)
                cycle.box(.58,side*.16,.251,.024,h+.909,h+.937,white)
            for t in (-.47,0,.47):site.obstruction(f,t,0,h,.64)
    for j,(x,z,width) in enumerate([(-12.83,-1.99,2.96),(-7.3,-2.56,2.31),(8.33,.53,3.52),(15.38,-2.25,2.51)]):
        for side in (-1.,1.):
            u=x+side*.50*width
            b.post(u,z,.097,2.12,3.34,steel,8)
            b.post(u,z,.103,2.955,3.017,mat('803628',METAL),8)
            b.post(u,z,.092,3.33,3.407,warning,8,.081)
        for t in np.arange(-width*.5+.18,width*.5-.09,.174):
            b.post(x+t,z,.024,2.35,3.01,steel,6)
        for y in (2.31,3.01):b.box(x,z,width,.079,y,y+.049,steel)
        for t in np.linspace(-.45*width,.45*width,7):site.obstruction(GATE,x+t,z,2.13,.56)
    # 灯柱后方的边界栏杆。靠近人行侧增加一组窄型不锈钢垃圾桶。
    for left,right,v in [(-36.,-17.21,-1.41),(17.24,32.47,-1.81)]:
        for i in np.arange(left,right,.146):
            b.post(i,v,.026,1.88,3.975,IRON,6)
        for i in np.arange(left,right,2.27):
            b.post(i,v,.074,1.846,4.12,IRON,8)
            site.obstruction(GATE,i,v,2.,.84)
        for h in (2.27,3.65):b.box(.5*(left+right),v,right-left,.066,h,h+.097,STEEL)
    for u,v in [(15.88,5.17),(-14.09,4.38)]:
        b.box(u,v,.93,.54,2.123,2.93,STEEL)
        b.box(u,v,.95,.56,2.94,2.99,SILVER)
        b.box(u,v,.92,.51,2.92,2.95,DARK)
        for s in (-1,1):
            b.box(u+s*.23,v+.276,.38,.034,2.193,2.633,mat('437d7a' if s<0 else '3a6178',METAL))
            b.box(u+s*.23,v+.276,.36,.039,2.692,2.858,DARK)
        site.obstruction(GATE,u,v,2.1,1.26)
    site.metrics['cycles']=8


def build(site):
    shelter(site)
    cycles_and_rails(site)
    markings(site)
    campus_car(site)
