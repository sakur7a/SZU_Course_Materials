"""沿致远门内两处实拍过街拓宽交叉口。通过绑定原道路网格确定标高和路缘过渡。"""
import numpy as np
from shapely.geometry import Polygon, LineString, box
from shapely.ops import triangulate, unary_union
from zhili_geometry import GATE,Parts,mat,ROAD,PAVING,METAL,IVORY


def ground_uv(u,v):
    """门前场地大致平缓。北口抬升，南侧保留低坡。"""
    north=max(0.,min(1.,(u-3)/25))
    flat=2.255+.047*north+.017*max(-.45,min(.6,(v-18)*.067))
    blend=max(0.,min(1.,(43.72+u)/4.,(38.36-v)/3.2,(v-8.38)/2.21,(28.41-u)/2.2))
    return flat*blend+(1-blend)*(2.141+.044*north)


def path(stations):
    a=[(x,y-h)for x,y,h in stations]
    b=[(x,y+h)for x,y,h in reversed(stations)]
    return Polygon(a+b).buffer(0)


def fill(part,poly,kind,rise=0.,walk=False):
    """将平面多边形按边界裁切为三角形，每个点使用统一高度函数。"""
    def emit(tri):
        a,b,c=[GATE.p(x,z,ground_uv(x,z)+rise)for x,z in list(tri.exterior.coords)[:3]]
        if np.cross(b-a,c-a)[1]<0:b,c=c,b
        part.mesh.tri(a,b,c,kind)
        if walk:walk.tri(a,b,c,IVORY)
    def clipped(item,depth=0):
        if item.area<.000016:return
        if hasattr(item,'geoms'):
            for g in item.geoms:clipped(g,depth)
            return
        if len(item.exterior.coords)==4 and not item.interiors:
            emit(item)
        elif depth<5:
            for face in triangulate(item):
                if face.area<.000016:continue
                if item.covers(face):emit(face)
                elif item.intersects(face):clipped(face.intersection(item),depth+1)
    # 不让横跨整条路的超长三角形把弯道细线悬空。
    x0,y0,x1,y1=poly.bounds
    for x in np.arange(np.floor(x0/4)*4,x1,4.):
        for y in np.arange(np.floor(y0/4)*4,y1,4.):
            clipped(poly.intersection(box(x,y,x+4,y+4)))


def build(site):
    lane=site.parts('approach')
    curb=site.parts('approach-kerb',GATE)
    paint=site.parts('road')
    deck=site.walk
    tar=mat('514f4d',PAVING,2.0)
    tile=mat('c1bfb4',PAVING,3.)
    trim=mat('d3d2cb',PAVING,4.)
    lines=mat('d4a240',ROAD)
    white=mat('e5dfcc',ROAD)
    stations=[(-45.,11.72,3.38),(-40,13.01,3.38),(-37,13.72,3.64),(-32,14.84,4.99),
              (-24,16.21,5.78),(-10,17.08,5.93),(0,17.72,5.88),(17.6,19.05,5.79),
              (22.8,19.48,5.47),(26,19.52,4.12),(28.38,19.45,3.39),(30.,19.49,3.32)]
    main=path(stations)
    side=Polygon([(12.25,17.10),(24.28,17.47),(24.62,26.66),(23.7,32.38),
                  (23.23,36.09),(22.63,40.1),(16.57,39.58),(15.97,34.14),(13.21,28.66)])
    # 门区预留进出通道。西南侧在两条既有道路之间保留弧形草岛。
    sw=Polygon([(-46.,24.22),(-41.4,23.62),(-38.8,22.88),(-37,20.53),
                (-36.2,16.1),(-25.88,16.26),(-28.1,26.13),(-36.87,30.33),(-45,30.9)])
    court=box(-4.5,3.22,4.5,17.0)
    road=unary_union([main,side,sw,court]).buffer(3.2,quad_segs=18).buffer(-3.2,quad_segs=18)
    # 东北角的浅 S 弯衔接台阶前的过街口，平面收至桥前原坡脚，保留上坡斜面自己的标高。
    corner=Polygon([(12.,7.7),(12.48,12.64),(17.87,13.26),(20.69,14.26),
                    (19.31,18.34),(19.78,19.71),(22.05,20.64),(24.97,20.7),
                    (27.72,16.08),(30.,16.04),(30.,7.7)])
    island=corner.buffer(-1.08,quad_segs=18).buffer(1.08,quad_segs=18)
    road=road.difference(island).buffer(.62,quad_segs=13).buffer(-.62,quad_segs=13).simplify(.012)
    bounds=box(-43.72,8.38,28.41,38.36)
    road=road.intersection(bounds)
    fill(lane,road,tar,walk=deck)
    cuts=unary_union([box(-49,4,-42.87,36),box(27.89,4,42,34),box(10,37.82,31,44),box(-7,1,7,9.46)])
    # 岗亭一侧铺装直达棚下原石材。草岛边缘只做窄收边，保留草面。
    islandSW=box(-46,15.2,-35.4,23.50)
    paved=unary_union([road.buffer(2.33).difference(islandSW),road.buffer(.142),
                      box(-16.2,8.94,16.49,12.83),box(14.8,10.27,27.9,21.11)])
    sidewalk=paved.difference(road).difference(cuts)
    fill(curb,sidewalk,tile,.109,deck)
    # 把高出草地的外沿封边，行走至弯道内侧时看不到悬空切面。
    outer=sidewalk.boundary.difference(road.buffer(.072))
    for line in getattr(outer,'geoms',[outer]):
        pts=list(line.coords)
        for p,q in zip(pts,pts[1:]):
            if abs(p[0]-q[0])+abs(p[1]-q[1])<.002:continue
            va=GATE.p(*p,ground_uv(*p)+.109)
            vb=GATE.p(*q,ground_uv(*q)+.109)
            dy=np.array([0.,-.38,0.])
            curb.mesh.quad(va+dy,va,vb,vb+dy,trim)
    edges=road.boundary.difference(cuts)
    for segment in getattr(edges,'geoms',[edges]):
        steps=max(1,int(segment.length/.628))
        for i in range(steps):
            a=segment.interpolate(i/steps,normalized=True)
            b=segment.interpolate((i+1)/steps,normalized=True)
            if a.distance(b)<.03:continue
            curb.beam((a.x,a.y,ground_uv(a.x,a.y)-.113),(b.x,b.y,ground_uv(b.x,b.y)-.113),
                      .166,.228,trim)
    # 黄线沿弧形路缘等距偏移。两处过街中心沿用原道路校准后的坐标。
    yellow=road.buffer(-.307).boundary.buffer(.063).difference(cuts)
    dash=[]
    center=LineString([(x,v)for x,v,_ in stations])
    for station in np.arange(1.12,center.length-2.7,6.78):
        a=center.interpolate(station)
        if abs(a.x+23.25)<3.4 or -6<a.x<4 or 9<a.x<25:continue
        b=center.interpolate(station+2.42)
        dash.append(LineString((a,b)).buffer(.081,cap_style=2))
    for t in (24.2,31.15):
        dash.append(LineString(((16.97,t),(17.39,t+2.42))).buffer(.08,cap_style=2))
    striped=[]
    for x in np.arange(-4.98,5.1,.865):
        striped.append(Polygon([(-23.25+t-.079*x,16.42+x+.079*t+k)
            for t,k in [(-1.52,0),(1.52,0),(1.52,.46),(-1.52,.46)]]))
    # 第二条过街斑马线朝向右侧步道，按地面引导线旋转，不沿原横街方向。
    for z in np.arange(21.61,31.65,.92):
        striped.append(Polygon([(20.98-.148*(z-22)+t,z+t*.148+k)
            for t,k in [(0,0),(3.04,0),(3.04,.456),(0,.456)]]))
    paintmask=road.buffer(-.34)
    limits=unary_union([box(-26,8,-20,25),box(18.59,21.2,26.5,32.24)])
    fill(paint,yellow,lines,.013)
    fill(paint,unary_union(dash).intersection(paintmask).difference(limits),white,.016)
    fill(paint,unary_union(striped).intersection(paintmask),white,.019)
    site.metrics['zebra_bars']=len(striped)
    site.metrics['curb_radius_m']=3.2
    site.metrics['dash_count']=len(dash)
    # 铸铁井盖带双圈和沟槽，投影与地面使用同一标高。
    for x,z in [(-29.6,17.85),(10.67,20.41),(18.58,23.92)]:
        h=ground_uv(x,z)
        p=Parts(curb.mesh,GATE.region(x,z))
        p.post(0,0,.388,h+.007,h+.020,mat('514d4b',METAL),24)
        p.post(0,0,.347,h+.020,h+.027,mat('65645d',METAL),24)
        for t in np.linspace(-.24,.24,9):
            p.box(0,t,2*(.31**2-t*t)**.5,.018,h+.025,h+.030,mat('383733',METAL))
