"""致理楼实拍补件。所有位置取自组团的校园坐标，不使用照片纹理。"""
from pathlib import Path
import json
import numpy as np
from zhili_geometry import (Frame, SITE, ASSETS, STONE, PLASTER, GLASS, METAL, LIGHT, ROOM,
    LOUVER, CEILING, PAVING, mat, IVORY, PALE, IRON, DARK, ALUMINUM, GRIT, SAND, BULB,
    WARM, MINT, GLAZE, SILVER, STEEL, UNDER, TUBE)


def wings():
    source=json.loads(SITE.read_text(encoding='utf8'))
    offset=np.array(source['origin_world'])[::2]
    return {k:np.array(ring)*[1,-1]+offset for k,ring in source['parts'].items()}


def lightbox(site,ring):
    initial={k:len(m.triangles) for k,m in site.groups.items()}
    lamp_start=len(site.sites)
    front=Frame.edge(ring[0],ring[1])
    shell=site.parts('l2-plaster',front)
    glass=site.parts('l2-recess',front)
    soffit=site.parts('l2-ceiling',front)
    lamps=site.parts('lamps',front)
    width=np.linalg.norm(ring[1]-ring[0])
    # 前景白墙的大小窗洞在两层分别排布。宽度、窗台高度和开灯组合按照照片估计。
    holes=[
        [(5.7,.69,0),(13.03,2.76,.81),(20.6,2.46,.03),(27.8,2.37,0),
         (34.0,.54,.27),(39.66,2.21,.04),(46.2,2.28,.56),(51.68,.58,.12)],
        [(10.52,3.16,.015),(16.21,.62,.95),(23.37,2.65,.03),(30.18,2.52,.27),
         (36.47,2.48,.51),(42.61,.54,0),(45.22,.76,.82),(50.2,2.48,.09)]]
    wall=mat('efecdc',PLASTER,.64)
    metal=mat('5e5e5c',METAL)
    for row,slots in enumerate(holes):
        bot=10.22+row*4.61
        sill=bot+1.29
        head=bot+3.51
        shell.band(-.07,width,-.244,.166,bot,sill,wall)
        shell.band(-.07,width,-.244,.166,head,bot+4.61,wall)
        start=-.07
        for j,(pos,w,brightness) in enumerate(slots):
            left,right=pos-.5*w,pos+.5*w
            shell.band(start,left,-.244,.166,sill,head,wall)
            start=right
            # 窗框、分缝、窗台均有实际深度，移动相机时可看到窗洞退进。
            for x in [left+.034,right-.034]:
                glass.box(x,-.155,.069,.18,sill,head,metal)
            glass.band(left,right,-.29,.109,sill,sill+.062,metal)
            glass.band(left,right,-.25,-.114,head-.069,head,metal)
            tint=('cee8e0' if row==0 else 'fff4cc') if j%3!=0 else 'ffe1a9'
            glass.band(left+.042,right-.042,-.269,-.238,sill+.059,head-.037,mat(tint,ROOM,brightness))
            if w>1.:
                div=3 if w>2.6 else 2
                for k in range(1,div):
                    glass.box(left+w*k/div,-.147,.058,.063,sill+.06,head,IRON)
                glass.band(left,right,-.17,-.114,sill+1.52,sill+1.568,IRON)
                if brightness>.16:
                    glass.band(left+.13,right-.09,-.204,-.18,head-.34,head-.293,mat('fff1c4',LIGHT,1.16))
        shell.band(start,width,-.244,.166,sill,head,wall)
    shell.band(-.07,width,-.45,.208,19.384,19.512,IVORY)
    # 前后两面的暖白架空层。连续顶板、嵌入式灯、柱、发亮后墙与遮蔽面各自成形。
    palette=[mat('fdf1dc',CEILING,.65),mat('f6e9d1',CEILING,.58)]
    for side,plane,length in [(0,front,width),(1,Frame.edge(ring[0],ring[9]),np.linalg.norm(ring[9]-ring[0]))]:
        if side:
            # 北面朝连廊，以深色竖框和少量透亮窗构成通高的玻璃侧立面。
            plane.v*=-1
        m=site.parts('l2-columns',plane)
        f=site.parts('l2-ceiling',plane)
        glow=site.parts('lamps',plane)
        gl=site.parts('l2-recess',plane)
        n=int(length/6.25)
        pitch=(length-3.6)/n
        m.band(0,length,-1.9,.30,6.24,6.67,IVORY)
        f.band(0,length,-6.6,.165,10.11,10.27,palette[side])
        m.band(.36,length-.4,-5.5,-5.33,6.68,10.19,mat('f4d8b3',CEILING,.73))
        # 架空层内侧的实墙、暖色门厅和深色竖向收口让灯光有受光面。
        for j in range(n):
            l=1.59+j*pitch
            m.box(l,-5.12,.51,.56,6.64,10.08,mat('bfad92',PLASTER,.52))
            if j%3!=0:
                gl.band(l+.62,l+pitch-.68,-5.20,-5.06,6.77,9.20,mat('bba67e',ROOM,.34 if j%2==0 else .49))
                m.band(l+.47,l+pitch-.55,-5.08,-4.88,9.19,9.30,STEEL)
                for t in (l+.64,l+pitch*.51,l+pitch-.7):
                    m.box(t,-5.02,.07,.158,6.76,9.19,metal)
        for j in range(n+1):
            x=1.64+j*pitch
            if x>.8:
                m.box(x,-1.15,.59,.65,6.62,10.186,mat('d5c5ad',PLASTER,.19))
                m.box(x,-1.15,.66,.68,6.68,6.81,GRIT)
            if j<n:
                x+=pitch*.49
                for d in [-1.14,-3.31]:
                    glow.box(x,d,pitch-.25,.157,9.982,10.14,mat('ffe9bb',LIGHT,2.67))
                for d in [-pitch*.36,pitch*.36]:
                    glow.box(x+d,-2.52,.17,3.61,9.97,10.14,mat('ffedd3',LIGHT,2.25))
                if not(side and x<7.0):site.light(plane,x,-1.00,9.75,8.67)
        # 首层设暗色透明感的窗格、局部亮门和入口导光条。
        m.band(.0,length,-.225,.012,2.29,6.21,GLAZE)
        openings=[(2.4,7.53),(18.5,24.4),(39.4,45.3)]
        for left,right in openings:
            for k in range(4):
                x=left+k*(right-left)/4
                m.box(x,.058,.083,.108,2.49,6.09,STEEL)
                gl.band(x+.043,x+(right-left)*.25-.043,.014,.022,2.55,5.86,mat('e5efdf',ROOM,.52 if k in (0,1) else .24))
            m.band(left,right,.023,.111,4.93,5.02,STEEL)
            glow.band(left,right,.026,.114,5.89,5.976,MINT)
            site.light(plane,(left+right)*.5,.8,5.71,7.66)
        for j in np.arange(.24,length-.1,1.66):
            m.box(j,.037,.057,.081,2.41,6.22,IRON)
        m.band(0,length,-.03,.082,4.88,4.929,IRON)
        if side:
            gl.band(.1,length-.04,-.035,.56,10.22,19.409,mat('26373e',GLASS))
            for j,x in enumerate(np.arange(.64,length-.6,1.43)):
                for k in range(2):
                    lit=(k==0 and (j//3)%8 in (0,1,3,5,6)) or (k==1 and j%13 in (2,3,9))
                    power=(.52+.12*((j*7)%5)) if lit else .017
                    gl.box(x,.607,1.36,.052,10.78+k*3.98,14.52+k*3.98,mat('fff2cb' if j%7<4 else 'c8dbe2',ROOM,power))
                m.box(x-.714,.651,.109,.19,10.27,19.412,mat('4e5451',LOUVER))
                m.box(x,.666,.044,.091,10.29,19.396,mat('6e726c',LOUVER))
                if j%8 in (0,2,3,4):
                    glow.box(x,.659,1.28,.053,13.67,13.85,mat('f7f1cd',LIGHT,1.33))
            for h in [11.8,14.62,16.7,18.73]:m.band(0,length,.622,.667,h,h+.062,IRON)
    # 照片里 2 层架空廊约为上方双层体量高度的六成。外壳、灯带、后墙和旧模型
    # 共用一段线性抬升，仅增加架空层净空，不改变扶手、台阶和连桥相接的位置。
    bottom,ceiling,rise=6.72,9.84,2.36
    site.profile=(bottom,ceiling,rise)
    for name,mesh in site.groups.items():
        begin=initial.get(name,0)
        if len(mesh.triangles)==begin:continue
        arr=np.array(mesh.triangles[begin:])
        arr[:,:,1]+=rise*np.clip((arr[:,:,1]-bottom)/(ceiling-bottom),0,1)
        mesh.triangles[begin:]=list(arr)
    for j in range(lamp_start,len(site.sites)):
        tag,x,y,z,r=site.sites[j]
        if tag=='L':
            site.sites[j]=(tag,x,y+rise*np.clip((y-bottom)/(ceiling-bottom),0.,1.),z,r+1.31 if y>9. else r)
    site.metrics['clearance_m']=round(10.11+rise-6.835,3)
    site.metrics['L2_openings']=sum(len(a)for a in holes)
    return front


def entry_steps(site,f):
    # 下端接校道一侧人行道，上端接原 L2 平台的 6.8 m 标高，与旧连桥留有贯通净空。
    parts=site.parts('steps',f)
    glow=site.parts('lamps',f)
    width=4.54
    v=5.87
    start=4.51
    y0,y1=2.635,6.835
    rise=(y1-y0)/27.
    step=.343
    def floor(x,z,w,depth,y,min_y,kind=SAND):
        parts.box(x,z,w,depth,min_y,y,kind)
        site.floor(f,x,z,w,depth,y)
    # 平台落地不能低于原微地形。下部用缓坡顺接外侧小路，避免草面穿过踏步。
    floor(3.37,6.025,2.30,4.83,y0,1.87)
    parts.beam((3.37,8.44,y0-.31),(3.37,10.83,1.943),2.3,.31,SAND)
    a,b,c,d=(f.p(x,z,h) for x,z,h in [(2.22,8.44,y0),(2.22,10.83,2.253),
                                        (4.52,10.83,2.253),(4.52,8.44,y0)])
    site.walk.quad(a,b,c,d,IVORY)
    for side in (-1,1):
        z=v+side*(width*.5+.016)
        parts.beam((2.22,z,1.86),(4.51,z,1.86),.17,.774,GRIT)
    x=start
    edges=[]
    for run in range(3):
        h0=y0+run*9*rise
        begin=x
        for j in range(9):
            h=h0+rise*(j+1)
            floor(x+step*.5,v,step+.002,width,h,h-.452)
            parts.box(x+.056,v,.080,width-.12,h,h+.009,GRIT)
            x+=step
        edges.append((begin,x,h0,h0+rise*9))
        d=1.33 if run<2 else 2.85
        floor(x+d*.5,v,d,width,h,h-.42)
        edges.append((x,x+d,h,h))
        for zz in (v-1.83,v+1.83):
            parts.box(x+.51,zz,.51,.52,1.88,h-.39,GRIT)
        x+=d
    # 上平台延伸到既有连桥边缘。
    # 接口的原桥面由 6.80 m 缓升至 6.95 m。加一块齐平收口石盖住两种铺装相交处。
    floor(x-1.425,2.985,2.85,1.42,6.938,6.40)
    metal=mat('9c9c92',METAL)
    # 旧桥移去一整跨后，补回梯口右侧剩余 1.05 m 栏板，并折回包住平台尽头。
    v0,v1=v-width*.5+.154,v+width*.5+.019
    parts.beam((16.36,3.50,6.365),(20.34,3.87,6.519),.106,.419,GRIT)
    parts.beam((x,3.77,6.487),(20.34,3.87,6.519),.132,1.20,IVORY)
    parts.beam((x,3.69,7.907),(20.34,3.77,7.96),.102,.093,metal)
    parts.beam((x,v0,y1-.41),(x,v1,y1-.41),.205,.78,IVORY)
    parts.beam((x,v0,7.907),(x,v1,7.907),.093,.094,metal)
    glow.beam((x+.069,v0,7.742),(x+.069,v1,7.742),.066,.12,TUBE)
    for z in np.linspace(v0,v1,5):
        parts.post(x,z,.042,y1+.311,7.969,metal,8)
    for z in np.linspace(v0,v1,12):site.obstruction(f,x,z,y1,.38)
    for a,b,lo,hi in edges:
        for side in [-1,1]:
            if side<0 and b>x-.05:continue
            z0=v+side*(width*.5+.018)
            parts.beam((a,z0,lo-.47),(b,z0,hi-.47),.245,.85,IVORY)
            for j in range(max(1,int((b-a)/1.1))):
                t=j/max(1,int((b-a)/1.1))
                h=lo+(hi-lo)*t
                parts.post(a+(b-a)*t,z0,.036,h+.335,h+1.12,metal,8)
                site.obstruction(f,a+(b-a)*t,z0,h,.33)
            # 休息平台一边留出上楼通道。
            parts.beam((a,z0,lo+1.079),(b,z0,hi+1.079),.11,.070,metal)
            glow.beam((a,z0+side*.066,lo+.914),(b,z0+side*.066,hi+.914),.082,.124,TUBE)
            glow.beam((a,z0+side*.129,lo+.268),(b,z0+side*.129,hi+.268),.057,.094,mat('fff7cc',LIGHT,.932))
        site.light(f,(a+b)*.5,v+1.74,(lo+hi)*.5+.962,4.6)
    site.metrics.update(stair_risers=27,stair_rise=round(rise,5),stair_start=f.p(start-.72,v,y0).tolist(),
                        stair_landing=f.p(x-1.45,v,y1).tolist(),stair_connection=f.p(x-1.45,2.29,6.938).tolist())


def labs(site,parts):
    # L3 内院面重复的细混凝土窗框、外廊栏杆和逐层亮起的转角交通核。
    ring=parts['L3']
    for side in (0,1):
        a,b=ring[side:side+2]
        f=Frame.edge(a,b)
        length=np.linalg.norm(b-a)
        structure=site.parts('laboratory',f)
        windows=site.parts('lab-windows',f)
        stone=mat('c4bba4',PLASTER,.21)
        band=mat('ddd2bd',PLASTER,.28)
        casing=mat('7c7263',METAL)
        n=round(length/3.67)
        bay=length/n
        pitch=(42.9-.25-6.6)/11
        for k in range(11):
            h=8.6+k*pitch
            structure.band(.05,length-.05,.01,.57,h+.08,h+.226,stone)
            structure.band(.05,length-.05,.395,.525,h+.33,h+.397,GRIT)
            structure.band(.05,length-.05,.401,.509,h+.95,h+.999,ALUMINUM)
            for j in range(n):
                x=(j+.5)*bay
                core=(side==0 and j==n-1) or (side==1 and j==0)
                # 少数相邻实验室共用一组日光灯，窗格变化由楼层与开间决定，视角变化不会跳动。
                lit=(j//2*59+17*k+side*61)%37
                energy=(.56 if (j*5+k)%4 else .93) if lit>(33 if side==0 else 27) else 0
                tint='ffedc2' if (j*11+3*k)%7<4 else 'e5eced'
                if core:
                    energy=.93 if k%5 in (0,1,3) else .62
                    tint='ffda8f'
                    windows.band(x-.50*bay,x+.50*bay,.07,.169,h+.23,h+pitch-.031,mat(tint,ROOM,energy))
                    structure.band(x-.50*bay,x+.50*bay,.177,.34,h+.10,h+.37,band)
                    structure.box(x,.250,.062,.078,h+.33,h+pitch-.01,ALUMINUM)
                else:
                    windows.band(x-bay*.5+.48,x+bay*.5-.38,-.429,-.364,h+.594,h+pitch-.346,mat(tint,ROOM,energy))
                    for dx in (-.51,.52):
                        structure.box(x+dx,-.253,.054,.10,h+.65,h+pitch-.39,casing)
                    structure.box(x,-.24,bay-.9,.086,h+pitch-.958,h+pitch-.903,casing)
                    structure.box(x-.41,.141,.73,.45,h+.24,h+.675,mat('746c60',LOUVER))
                    if energy>.1:
                        windows.box(x-.06,-.309,1.46,.077,h+pitch-.849,h+pitch-.777,mat(tint,LIGHT,1.22))
                    structure.box(x-.45*bay,.387,.073,.076,h+.208,h+1.,SILVER)
                structure.box(j*bay+.077,.194,.179,.521,h+.195,h+pitch+.11,band)
        # 照片中顶层的矩形通透构架。
        for j in range(n+1):
            structure.box(j*bay,.093,.188,.41,44.83,46.91,band)
        structure.box(length*.5,.07,length+.175,.51,46.83,47.13,band)
        for j in range(0,n+1,2):
            structure.box(j*bay,-1.39,.161,3.05,46.85,47.04,stone)
    # L1 低层采用深色连续带窗和细横框，窗内只露出少量暖光。
    a,b=parts['L1_low'][0:2]
    f=Frame.edge(a,b); length=np.linalg.norm(b-a)
    for j in (False,True):
        if j:
            a,b=parts['L1_low'][-2:]
            f=Frame.edge(a,b);length=np.linalg.norm(b-a)
        q=site.parts('l1-bands',f)
        for k in range(2,7):
            base=2.+3.3*k
            q.band(0,length,.032,.157,base+.17,base+3.118,mat('263037',GLASS))
            q.band(0,length,.012,.27,base-.095,base+.175,mat('d2d3cb',PLASTER))
            q.band(0,length,.155,.193,base+2.32,base+2.415,SILVER)
            for x in np.arange(1.7+(k%2)*3.5,length,7.8):
                q.box(x,.181,.092,.124,base+.153,base+3.19,ALUMINUM)
                if (k==4 and x>10 and x<18) or k==3 and x>19:
                    q.box(x-.63,.165,1.052,.012,base+.29,base+2.22,mat('f4eed6',ROOM,.46))
        q.band(0,length,.002,.264,25-.114,25+.08,IVORY)


def build(site):
    parts=wings()
    fr=lightbox(site,parts['L2'])
    entry_steps(site,fr)
    labs(site,parts)
