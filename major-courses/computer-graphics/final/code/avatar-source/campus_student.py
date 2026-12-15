"""粤海校园学生的可编辑模型。几何和绑定以米为单位，+X 是人物左侧，-Y 是正面。"""
import math
from math import sin, cos, pi, copysign
from mathutils import Vector

# 每个关节用父节点和绝对绑定位置描述。同一份数据用于 Blender 骨架和 OpenGL 蒙皮。
JOINTS = {
    'Hips': (None, (0, 0, .935)),
    'Spine': ('Hips', (0, 0, 1.010)),
    'Chest': ('Spine', (0, 0, 1.220)),
    'Head': ('Chest', (0, -.014, 1.535)),
    'Pack': ('Chest', (0, .112, 1.393)),
}
SIDES = (('L', 1), ('R', -1))
for side, s in SIDES:
    JOINTS.update({
        'UpperArm.'+side: ('Chest', (.182*s, 0, 1.424)),
        'LowerArm.'+side: ('UpperArm.'+side, (.245*s, 0, 1.132)),
        'Hand.'+side: ('LowerArm.'+side, (.284*s, -.023, .873)),
        'Fingers.'+side: ('Hand.'+side, (.291*s, -.029, .792)),
        'Tips.'+side: ('Fingers.'+side, (.288*s, -.029, .750)),
        'Thigh.'+side: ('Hips', (.090*s, 0, .935)),
        'Shin.'+side: ('Thigh.'+side, (.090*s, -.016, .494)),
        'Shoe.'+side: ('Shin.'+side, (.090*s, 0, .082)),
    })
PIVOTS = {name: Vector(p) for name, (_, p) in JOINTS.items()}

# 自制调色板。材质在 Blender 中可单独替换，游戏端共享一张小纹理。
COLORS = {
    'Skin': 'e4ab81', 'Blush': 'ce876b', 'Lip': '8e4e46', 'Lid': '663e34',
    'Eye': '29212a', 'Hazel': '59392e', 'Light': 'fff3d8',
    'Hair': '29252a', 'Lock': '393035', 'Shade': '201d25', 'Chestnut': '453837',
    'Jade': '257c7b', 'Lagoon': '31918c', 'Pine': '1b555b', 'Ocean': '173e49',
    'Chalk': 'f6edda', 'Seam': 'b9c7bc', 'Honey': 'ffbb56', 'Orange': 'd35b35',
    'Denim': '34425b', 'Pocket': '405069', 'Fold': '30394e', 'Navy': '232c40',
    'Rubber': '33333c', 'Cement': 'a4acb3', 'Laces': 'fffaf0',
    'Canvas': 'bd693b', 'Ochre': 'd58543', 'Peach': 'f6b560', 'Leather': '73402d',
    'Buckle': 'd7b67b', 'Graphite': '403846', 'Band': '2b2934', 'OceanBlue': '679fae',
}
def color(name):
    return bytes.fromhex(COLORS[name])


def blend(a, b, v):
    return (a, b, max(0., min(1., v)))


def torso(z):
    if z < 1.12:
        return blend('Hips', 'Spine', (z-.955)/.165)
    return blend('Spine', 'Chest', (z-1.12)/.221)


def sidepow(x, p):
    return copysign(abs(x)**p, x)


class Tailor:
    """用横截面缝合服装和肢体。环间采用同一拓扑，缝线随相邻骨骼一起变形。"""
    def __init__(self):
        self.xyz, self.skin, self.faces, self.material = [], [], [], []
        self.sections = {}

    def begin(self, section):
        self.sections[section] = len(self.xyz)

    def add(self, xyz, weight):
        self.xyz.append(Vector(xyz))
        if isinstance(weight, str):
            weight = (weight, weight, 0.)
        self.skin.append(weight)
        return len(self.xyz)-1

    def face(self, indices, mat):
        self.faces.append(tuple(indices))
        self.material.append(mat)

    def join(self, rings, mat, caps=True):
        n = len(rings[0])
        shade = lambda j, i: mat(j, i) if callable(mat) else mat
        for j, (a,b) in enumerate(zip(rings, rings[1:])):
            for i in range(n):
                k = (i+1) % n
                self.face((a[i],a[k],b[k],b[i]), shade(j,i))
        if caps:
            self.face(rings[0][::-1], shade(0,0))
            self.face(rings[-1], shade(len(rings)-2,0))

    def loft(self, rows, mat, weight, n=16, power=1., shape=None, caps=True):
        # 行为 z,中心x,中心y,半宽,半深，可逐行给超椭圆指数。
        rings=[]
        for j, row in enumerate(rows):
            z,x,y,rx,ry=row[:5]
            e=row[5] if len(row)>5 else power
            ring=[]
            for i in range(n):
                a=2*pi*i/n
                p=Vector((x+rx*sidepow(sin(a),e), y-ry*sidepow(cos(a),e), z))
                if shape:
                    shape(p,j,a)
                ring.append(self.add(p, weight(p.z) if callable(weight) else weight))
            rings.append(ring)
        self.join(rings, mat, caps)

    def bulb(self, p, radii, mat, wt, n=10, m=7, tilt=0):
        x,y,z=p
        rx,ry,rz=radii
        rings=[]
        for j in range(m):
            a=-1.49+2.98*j/(m-1)
            rings.append((z+rz*sin(a),x,y,rx*cos(a),ry*cos(a)))
        def skew(v,j,a):
            v.z+=tilt*(v.x-x)
        self.loft(rings,mat,wt,n,shape=skew if tilt else None)

    def tube(self, line, width, mat, wt, n=7, normal=(0,1,0), flat=1.):
        # 沿折线平行移动截面，长带、短发和鞋带都能沿曲线变宽或变窄。
        path=[Vector(x) for x in line]
        rings=[]
        for j,c in enumerate(path):
            t=(path[min(len(path)-1,j+1)]-path[max(0,j-1)]).normalized()
            h=Vector(normal).cross(t)
            if h.length<.00001:
                h=Vector((1,0,0)).cross(t)
            if h.length<.00001:
                h=Vector((0,0,1)).cross(t)
            h.normalize()
            k=t.cross(h).normalized()
            if j and h.dot(prev)<0:
                h,k=-h,-k
            prev=h
            r=width[j] if isinstance(width,(list,tuple)) else width
            w=wt(c.z) if callable(wt) else wt
            rings.append([self.add(c+r*(h*cos(2*pi*i/n)+k*(flat*sin(2*pi*i/n))), w) for i in range(n)])
        self.join(rings,mat)

    def slab(self, center, span, mat, wt, bevel=.003):
        x,y,z=center
        a,b,h=(d*.5 for d in span)
        e=min(a*.38,b*.38,h*.55,bevel)
        self.loft([(z-h,x,y,a-e,b-e),(z-h+e,x,y,a,b),(z+h-e,x,y,a,b),(z+h,x,y,a-e,b-e)],
                  mat,wt,n=12,power=.32)


def jacket(g):
    g.begin('Jacket')
    # 拉链轻薄外套，肩部有两条奶白拼片，衣摆的松紧带与褶皱分开建模。
    def fold(p,j,a):
        strength=.007*max(0,1-abs(p.z-1.055)*6)
        p.z+=strength*sin(3*a+.7*j)+.005*cos(a)
        p.y+=strength*(sin(6*a+1.8*j)-.3)
        if j>=11:
            p.z+=.015*abs(cos(a))
    rows=[(.904,0,.001,.159,.117),(.924,0,.001,.165,.120),(.957,0,.001,.168,.119),
          (.963,0,.002,.169,.120),(.984,0,.001,.174,.120),(1.008,0,.001,.169,.112),
          (1.034,0,.002,.170,.118),(1.077,0,.002,.158,.111),(1.130,0,.002,.160,.115),
          (1.240,0,.000,.169,.119),(1.294,0,-.004,.185,.125),
          (1.349,0,-.004,.196,.121),(1.370,0,-.004,.200,.119),
          (1.422,0,.000,.202,.104),(1.451,0,.002,.169,.092),
          (1.470,0,.001,.109,.080),(1.485,0,.000,.079,.074)]
    def panel(j,i):
        if j==0:return 'Ocean'
        if j==1:return 'Pine'
        if j==10:return 'Chalk'
        if j==11:return 'Seam'
        if j>=12:return 'Pine'
        if i in (5,6,17,18):return 'Pine'
        return 'Jade'
    g.loft(rows,panel,torso,24,.91,fold)
    # T 恤领口与立领
    g.loft([(1.448,0,0,.084,.074),(1.485,0,0,.087,.080),
            (1.488,0,-.002,.075,.069)],'Chalk','Chest')
    g.loft([(1.447,0,.018,.102,.089),(1.483,0,.019,.114,.100),
            (1.491,0,.021,.112,.088),(1.493,0,.019,.096,.079)],
           lambda j,i:'Jade' if j==0 else 'Lagoon','Chest',20)
    g.loft([(1.457,0,0,.067,.065),(1.512,0,-.007,.059,.061),
            (1.559,0,-.011,.057,.06),(1.60,0,-.011,.062,.065)],'Skin',
           lambda z:blend('Chest','Head',(z-1.49)/.085))
    zipper=[(0,y-ry-.005,z+.005) for z,x,y,rx,ry in rows[:14]]
    zipper.extend([(0,-.098,1.462),(0,-.086,1.478)])
    g.tube(zipper,.0054,'Ocean',torso,n=6)
    g.slab((0,-.112,1.418),(.013,.015,.047),'Honey','Chest')
    for s in [1,-1]:
        g.tube([(.079*s,-.104,1.034),(.106*s,-.091,1.083),(.138*s,-.071,1.159)],
               .006,'Pine',torso)
        g.tube([(.073*s,-.094,1.463),(.074*s,-.120,1.433),(.068*s,-.13,1.358)],
               .0033,'Chalk','Chest')
        g.tube([(.068*s,-.13,1.371),(.068*s,-.13,1.344)],.004,'Honey','Chest')
    # 前胸缝制的小型书页徽章
    for s in [-1,1]:
        g.tube([(.072+s*.018,-.128,1.301),(.072+s*.018,-.127,1.326),
                (.072,-.136,1.321)],.003,'Chalk','Chest',n=5)
    g.tube([(.054,-.131,1.301),(.072,-.134,1.297),(.09,-.129,1.301)],.003,'Honey','Chest',n=5)


def arms(g,side,s):
    g.begin('Sleeve.'+side)
    upper,lower,hand,fingers,tips=(b+'.'+side for b in ('UpperArm','LowerArm','Hand','Fingers','Tips'))
    def sleeve(z):
        if z>=1.408:
            return blend(upper,'Chest',.20*(z-1.408)/.085)
        return blend(lower,upper,(z-1.064)/.133)
    # A 字绑定姿势。肘部和腕口加入额外截面，屈臂时保留袖管厚度。
    rows=[(.876,.283,-.023,.041,.043),(.890,.283,-.022,.044,.044),(.917,.281,-.019,.047,.048),
          (.926,.280,-.019,.054,.053),(.942,.278,-.018,.052,.051),(.976,.274,-.017,.055,.054),
          (1.037,.266,-.012,.058,.060),(1.081,.256,-.006,.059,.063),
          (1.104,.251,-.004,.057,.060),(1.131,.245,0,.063,.068),(1.154,.241,0,.060,.065),
          (1.194,.233,0,.060,.065),(1.275,.213,0,.065,.073),(1.335,.201,0,.070,.077),
          (1.370,.193,0,.075,.082),(1.383,.190,0,.076,.081),(1.420,.179,0,.074,.078),
          (1.453,.170,0,.068,.069),(1.473,.162,0,.056,.053),(1.489,.149,0,.021,.025)]
    def stripe(j,i):
        if j in (0,1):return 'Ocean'
        if j==2:return 'Lagoon'
        if j==14:return 'Seam'
        if j==13:return 'Chalk'
        if j>14:return 'Pine'
        if i in ((3,4) if s>0 else (11,12)):return 'Lagoon'
        return 'Jade'
    def wrinkle(v,j,a):
        if 2<j<13:
            v.z+=.006*cos(a+j*1.25)
        if j>12:
            v.z+=.009*cos(a)
    g.loft([(z,x*s,y,w,h) for z,x,y,w,h in rows],stripe,sleeve,16,.98,wrinkle)
    # 腕、拇指、四指有独立体积，四指近节和末节可以分别弯曲。
    def palm(z):
        if z>.86:
            return blend(hand,lower,(z-.86)/.03)
        return blend(fingers,hand,(z-.785)/.024)
    g.loft([(.783,.290*s,-.029,.014,.034),(.796,.291*s,-.029,.019,.040),
            (.826,.286*s,-.027,.024,.041),(.856,.284*s,-.023,.022,.032),
            (.889,.281*s,-.021,.027,.034)],'Skin',palm,14,.81)
    g.tube([(.278*s,-.049,.838),(.263*s,-.067,.819),(.254*s,-.070,.794),
            (.252*s,-.066,.783)],[.016,.014,.010,.007],'Skin',hand,n=7)
    for j,length in enumerate([.074,.082,.076,.059]):
        y=-.058+j*.019
        x=.291*s
        z=.795-length
        def curl(h):
            if h>.78:return blend(fingers,hand,(h-.78)/.024)
            return blend(tips,fingers,(h-.739)/.023)
        g.loft([(z,x-.017*s,y,.004,.005),(z+.006,x-.016*s,y,.008,.008),
                (.751,x-.006*s,y,.009,.009),(.774,x-.001*s,y,.009,.009),
                (.800,x,y,.011,.0098)],'Skin',curl,8)


def legs(g,side,s):
    g.begin('Joggers.'+side)
    thigh='Thigh.'+side
    shin='Shin.'+side
    shoe='Shoe.'+side
    def wt(z):
        if z>=.846:return blend(thigh,'Hips',(z-.846)/.124)
        return blend(shin,thigh,(z-.427)/.138)
    # 大腿向小腿收窄，裤管在膝部和脚踝留有松量。
    rows=[(.153,.09,0,.046,.051),(.166,.09,0,.049,.052),(.196,.09,-.002,.050,.052),
          (.203,.09,-.002,.056,.056),(.224,.09,0,.059,.059),(.247,.09,-.002,.054,.054),
          (.258,.09,0,.057,.060),(.335,.09,.001,.063,.072),(.399,.09,0,.062,.071),
          (.443,.09,-.006,.06,.064),(.471,.09,-.008,.064,.066),(.493,.09,-.011,.063,.070),
          (.512,.09,-.011,.065,.067),(.552,.09,-.007,.064,.072),
          (.610,.09,-.002,.072,.080),(.707,.089,0,.082,.091),
          (.801,.086,0,.090,.098),(.847,.078,.001,.094,.106),
          (.889,.071,.001,.097,.107),(.93,.068,.001,.092,.102),(.978,.066,0,.083,.092)]
    def folded(p,j,a):
        if j in (3,4,5,6,9,10,11,12,13):
            p.z+=.012*sin(a+j*1.59)
        if j>=15 and p.x*s<.027:
            p.z+=.01*cos(a)
    def stripe(j,i):
        if j<2:return 'Navy'
        if j==2 or j==4:return 'Fold'
        if i in ((4,5) if s>0 else (14,15)):return 'Fold'
        return 'Denim'
    g.loft([(z,x*s,y,w,h) for z,x,y,w,h in rows],stripe,wt,20,.90,folded)
    # 侧袋、锁边和运动袜。
    g.tube([(.149*s,-.070,.750),(.165*s,-.052,.798),(.172*s,-.036,.833),
            (.175*s,-.022,.862)],.0055,'Navy',wt)
    g.loft([(.081,.09*s,0,.039,.041),(.121,.09*s,0,.042,.044),
            (.140,.09*s,0,.042,.044),(.148,.09*s,0,.042,.045),(.172,.09*s,0,.043,.045)],
           lambda j,i:'Lagoon' if j==2 else 'Chalk',shin,14)
    g.begin('Trainer.'+side)
    # 鞋底保留水平的承重段和上翘的前后缘，踝关节距地面 82 mm。
    def toe(p,j,a):
        p.z+=.013*max(0.,(-p.y-.140)/.061)**2+.005*max(0.,(p.y-.038)/.028)**2
        p.x+=s*max(0.,-p.y)*.039
    sole=[(.0,.09*s,-.067,.051,.127),(.006,.09*s,-.067,.057,.131),
          (.013,.09*s,-.067,.058,.132),(.019,.09*s,-.067,.059,.132),
          (.036,.09*s,-.067,.058,.130),(.041,.09*s,-.066,.055,.129)]
    g.loft(sole,lambda j,i:('Rubber','Rubber','Cement','Laces','Chalk')[j],shoe,22,.73,toe)
    g.loft([(.038,.09*s,-.067,.056,.129),(.051,.09*s,-.068,.056,.127),
            (.064,.09*s,-.064,.055,.122),(.072,.09*s,-.051,.054,.103),
            (.093,.09*s,-.018,.052,.074),(.110,.09*s,-.005,.050,.059),
            (.119,.09*s,0,.048,.051)], lambda j,i:'Pine' if j==0 or (8<=i<=11 and j>=2) else
           'Jade' if j in (1,5) else 'Seam' if j<3 else 'Chalk',shoe,20,.82,toe)
    for k in range(3):
        h=.081+.008*k
        y=-.135+.022*k
        g.tube([(.065*s,y+.007,h-.004),(.094*s,y,h),(.120*s,y+.007,h-.004)],
               .0033,'Laces',shoe,5)
    g.tube([(.090*s,.053,.058),(.090*s,.055,.098),(.090*s,.046,.129)],
           [.011,.011,.007],'Honey',shoe,7,flat=.48)
    g.tube([(.145*s,-.115,.057),(.146*s,-.081,.052),(.146*s,-.031,.079),
            (.14*s,-.008,.094)],.008,'Ocean',shoe,7,normal=(1,0,0),flat=.42)


def backpack(g):
    g.begin('Daypack')
    # 肩带随胸廓，两根侧带从腋下绕回包底。包体通过上方挂点获得独立的小幅摆动。
    wt='Pack'
    for s in [-1,1]:
        g.tube([(.092*s,.155,1.36),(.111*s,.106,1.404),(.127*s,.071,1.454),
                (.134*s,.017,1.477),(.130*s,-.04,1.467),(.125*s,-.086,1.447),
                (.106*s,-.117,1.38),(.108*s,-.120,1.315),(.122*s,-.102,1.243),
                (.143*s,-.076,1.199)],.026,'Band',torso,10,normal=(0,1,-.4),flat=.46)
        g.tube([(.143*s,-.076,1.199),(.165*s,-.026,1.156),(.163*s,.043,1.124),
                (.139*s,.146,1.095),(.110*s,.184,1.085)],.016,'Graphite',
               lambda z:blend('Spine','Pack',(1.19-z)/.096),8,normal=(1,0,0),flat=.56)
        g.slab((.120*s,-.113,1.254),(.039,.016,.027),'Buckle',torso(1.254))
        g.slab((.120*s,-.124,1.254),(.024,.006,.012),'Band',torso(1.254))
    g.tube([(-.041,.141,1.393),(-.037,.140,1.45),(0,.141,1.456),
            (.037,.140,1.45),(.041,.141,1.393)],.010,'Leather',wt)
    g.loft([(1.028,0,.173,.109,.056),(1.043,0,.176,.130,.079),
            (1.076,0,.175,.139,.082),(1.092,0,.175,.140,.083),
            (1.207,0,.165,.138,.082),(1.317,0,.157,.135,.077),
            (1.366,0,.157,.126,.073),(1.399,0,.154,.095,.062),(1.406,0,.149,.059,.047)],
           lambda j,i:'Band' if j<=1 else 'Leather' if j==2 or i in [5,15] else 'Canvas',
           wt,20,.60)
    # 包盖滚边、外袋、拉链、织唛和两根皮搭扣。
    g.loft([(1.215,0,.232,.089,.012),(1.227,0,.230,.126,.022),
            (1.244,0,.230,.134,.023),(1.336,0,.219,.133,.022),
            (1.379,0,.204,.12,.027),(1.402,0,.177,.095,.038),
            (1.411,0,.153,.059,.042)],
           lambda j,i:'Leather' if j==0 else 'Peach' if j==1 else 'Ochre',wt,16,.56)
    g.loft([(1.065,0,.252,.090,.024),(1.076,0,.252,.115,.039),
            (1.158,0,.246,.115,.039),(1.169,0,.246,.111,.039),
            (1.176,0,.244,.096,.030)],lambda j,i:'Navy' if j==2 else 'Denim',wt,16,.54)
    for s in [-1,1]:
        g.tube([(.083*s,.257,1.181),(.083*s,.258,1.241),(.083*s,.247,1.303),
                (.083*s,.237,1.346)],.012,'Leather',wt,8,flat=.42)
        g.slab((.083*s,.262,1.224),(.030,.012,.032),'Buckle',wt)
        g.slab((.083*s,.270,1.227),(.018,.006,.018),'Leather',wt)
        g.slab((.083*s,.260,1.196),(.020,.008,.038),'Leather',wt)
    g.slab((0,.256,1.298),(.082,.009,.044),'Chalk',wt)
    g.slab((0,.262,1.298),(.069,.006,.031),'Pine',wt)
    # 两道折线组成校园山形织标。
    for x in [-.011,.009]:
        g.tube([(x-.014,.267,1.290),(x,.267,1.307),(x+.014,.267,1.290)],
               .0029,'Chalk',wt,5)
    g.slab((-.067,.291,1.147),(.015,.009,.035),'Honey',wt)
    g.tube([(-.107,.289,1.092),(.107,.289,1.092)],.003,'Pocket',wt,5)
    # 侧边小水瓶和束口袋
    g.loft([(1.078,-.145,.179,.031,.033),(1.20,-.145,.179,.031,.033),
            (1.23,-.145,.179,.027,.030),(1.245,-.145,.179,.021,.023),
            (1.264,-.145,.179,.021,.023)],lambda j,i:'Cement' if j==1 else 'OceanBlue' if j<3 else 'Band',wt,12)
    g.loft([(1.056,-.134,.177,.022,.036),(1.08,-.137,.177,.046,.053),
            (1.178,-.137,.177,.046,.056),(1.191,-.137,.177,.047,.057)],
           lambda j,i:'Band' if j==2 else 'Denim',wt,12,.76)


def head(g):
    g.begin('Face')
    h='Head'
    # 下颌逐渐收窄，下巴略向前。眼窝与鼻梁直接塑在同一个面部曲面上。
    contour=[(1.500,-.056,.023,.033),(1.506,-.050,.043,.054),(1.522,-.038,.062,.072),
             (1.549,-.026,.076,.086),(1.573,-.018,.084,.095),(1.59,-.017,.089,.097),
             (1.610,-.013,.088,.099),(1.623,-.012,.088,.099),
             (1.638,-.010,.089,.105),(1.663,-.008,.091,.107),
             (1.692,-.005,.088,.101),(1.716,-.003,.074,.082),
             (1.738,-.004,.048,.050),(1.744,-.005,.020,.023)]
    def nose(p,j,a):
        if cos(a)>.70:
            p.y-=(0,.002,.001,.002,.021,.015,.009,.005,.002,0,0,0,0,0)[j]*math.exp(-(p.x/.0125)**2)
    g.loft([(z,0,y,w,d) for z,y,w,d in contour],'Skin',h,36,.96,nose)
    for s in [-1,1]:
        g.bulb((.087*s,-.005,1.599),(.016,.019,.031),'Skin',h,12)
        g.bulb((.098*s,-.011,1.600),(.006,.011,.020),'Blush',h)
        # 眼睛略有弧度，眼睑和眉毛各自独立，远景仍能辨别视线。
        g.bulb((.036*s,-.101,1.606),(.018,.006,.007),'Light',h,12,7,s*.048)
        g.bulb((.035*s,-.106,1.606),(.0077,.0036,.0075),'Hazel',h,10)
        g.bulb((.035*s,-.109,1.607),(.005,.0019,.0057),'Eye',h)
        g.bulb((.035*s+.002,-.111,1.610),(.0021,.001,.0021),'Light',h,n=7,m=5)
        g.tube([(.017*s,-.108,1.606),(.031*s,-.11,1.613),(.045*s,-.105,1.614),
                (.057*s,-.098,1.610)],[.001,.0024,.0023,.0007],'Lid',h,6)
        g.tube([(.017*s,-.113,1.63),(.031*s,-.111,1.634),(.047*s,-.104,1.637),
                (.065*s,-.088,1.633)],[.0028,.0044,.0039,.0012],'Lock',h,7)
        g.bulb((.008*s,-.120,1.569),(.005,.003,.003),'Blush',h,n=8,m=5)
    g.tube([(-.025,-.109,1.546),(-.014,-.114,1.543),(0,-.116,1.542),
            (.014,-.114,1.543),(.025,-.109,1.546)],[.0009,.0019,.0022,.0018,.001],'Lip',h,n=7)
    g.tube([(-.015,-.112,1.537),(0,-.114,1.535),(.015,-.112,1.537)],
           [.0006,.002,.0006],'Blush',h,n=6)
    g.begin('Hair')
    # 后颈、鬓角与额前发际线高度各不相同。头顶偏分，外层发束顺着后脑勺收尖。
    rings=[]
    count=36
    for j in range(12):
        ring=[]
        v=j/11
        for i in range(count):
            a=2*pi*i/count
            top=max(-1,min(1,cos(a)))
            end=1.94-.53*top+.060*sin(3*a)
            b=end*(1-v)+.026*v
            x=.104*sin(a)*sin(b)-.008*v
            y=-.003-.124*cos(a)*sin(b)
            z=1.642+.121*cos(b)+.0026*sin(4*a-.61*j)*sin(b)
            ring.append(g.add((x,y,z),h))
        rings.append(ring)
    g.join(rings,'Hair')
    for s in [-1,1]:
        g.tube([(.080*s,-.045,1.68),(.086*s,-.043,1.641),(.084*s,-.033,1.596)],
               [.022,.015,.006],'Hair',h,9,normal=(1,0,0),flat=.73)
    # 偏分刘海用沿头形的曲线，最前方留出眼睛。
    for i in range(9):
        sign=1 if i<6 else -1
        tip=-.023+.023*i if i<6 else -.046-.021*(i-6)
        offset=tip+.032
        pts=[(-.032,.008-.015*cos(i),1.753),
             (-.036+.44*offset,-.051,1.752+.007*sin(1.7*i)),
             (-.049+.87*offset,-.098+.032*abs(tip)*10,1.725+.011*sin(i)),
             (tip-.019*sign,-.125+.047*(tip/.09)**2,1.687+.012*sin(i)),
             (tip,-.122+.048*(tip/.087)**2,1.646+.021*cos(i*2.4))]
        g.tube(pts,[.013,.019,.021,.018,.0018],
               ('Hair','Lock','Hair','Shade')[i%4],h,8,normal=(0,-1,1),flat=.57)
    for i in range(27):
        a=1.025+(2*pi-2.05)*i/26+.032*sin(i*7.25)
        b1=1.94-.53*cos(a)+.060*sin(3*a)+.112+.106*sin(i*2.4)
        path=[]
        for u in (0.,.24,.49,.72,.86,1.):
            b=.25+(b1-.25)*u
            t=a-.63*(1.-u)+.15*sin(i*1.8+u*3.7)
            puff=.005*sin(3*a+u*1.98)+.003*cos(i*4.13)
            path.append(((.105+puff)*sin(t)*sin(b)-.009*(1-u),
                         -.003-(.124+puff)*cos(t)*sin(b),1.646+.123*cos(b)))
        g.tube(path,[.014,.017,.018,.016,.009,.0012],('Hair','Hair','Lock','Hair','Shade')[i%5],
               h,8,normal=(sin(a),-cos(a),.4),flat=.39)
    for i in range(7):
        y=-.022+i*.009
        g.tube([(-.052,y-.02,1.746),(-.012,y,1.761+.004*cos(i*1.52)),
                (.024,y+.013,1.763+.005*cos(i*1.8)),(.071,y+.016,1.732+.010*sin(i))],
               [.007,.013,.008,.0006],('Hair','Lock','Shade')[i%3],h,6,normal=(0,0,1),flat=.66)
    # 调整下颌和衣领的间距，抬头时颈部仍能遮住接缝。
    for p in g.xyz[g.sections['Face']:]:
        p.x*=.94
        p.z=1.761+(p.z-1.766)*.918
        p.y=p.y*.973-.007


def student():
    g=Tailor()
    g.begin('Waist')
    g.loft([(.833,0,0,.043,.047),(.860,0,.003,.124,.081),(.908,0,.006,.149,.092),
            (.964,0,0,.149,.107),(.989,0,0,.138,.102)],'Denim','Hips',20,.91)
    jacket(g)
    for side,s in SIDES:
        arms(g,side,s)
        legs(g,side,s)
    backpack(g)
    head(g)
    assert len(g.xyz)==len(g.skin) and len(g.faces)==len(g.material)
    return g
