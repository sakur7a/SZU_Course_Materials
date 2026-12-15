"""以脚底目标和躯干节奏为输入生成校园人物动作，X 向左，-Y 向前，Z 向上。"""
from math import sin, cos, sqrt, pi
from mathutils import Vector, Quaternion
from campus_student import JOINTS, PIVOTS, SIDES

WALK_STRIDE, RUN_STRIDE = 1.56, 3.54
# 每段的动作名称、起始帧、运行采样帧数、是否循环。循环在 Blender 中另存一次首帧。
CLIPS = (
    ('Idle', 1, 24, True), ('Walk', 31, 48, True), ('Run', 85, 48, True),
    ('Jump', 141, 25, False), ('Leap left', 171, 25, False),
    ('Leap right', 201, 25, False), ('Land', 231, 13, False),
)
X, Y, Z = Vector((1,0,0)), Vector((0,1,0)), Vector((0,0,1))
FRONT = -Y


def spline(keys, t):
    """各节点指定相位、值和一阶导数，交接处速度连续。"""
    for (start, a, da), (end, b, db) in zip(keys, keys[1:]):
        if t <= end:
            dt=end-start
            u=(t-start)/dt
            return a+(b-a)*u*u*(3-2*u)+dt*u*(1-u)*((1-u)*da-u*db)
    return keys[-1][1]


def target(t, running):
    # 鞋跟触地、全掌承重、前掌蹬地、折膝回收、向前送脚。支撑期速度抵消根节点前进量。
    if running:
        duration,hit,stride=.24,.250,RUN_STRIDE
        pitch=spline(((0,-.055,.7),(.066,0,0),(.12,0,0),(.24,.96,5.6),(.409,1.32,0),
                      (.62,1.01,-3.55),(.805,.27,-4.8),(.93,-.105,0),(1,-.055,.7)),t)
        swing=((.353,-.744,0),(.55,-.484,2.9),(.725,.017,3.0),(.885,.39,0),(.953,.35,-1.8))
        lift=((.313,.096,1.78),(.481,.317,.57),(.547,.337,0),(.744,.207,-1.00),
              (.885,.086,-1.00),(.952,.031,-.98))
    else:
        duration,hit,stride=.55,.339,WALK_STRIDE
        pitch=spline(((0,-.222,1.5),(.088,0,0),(.355,0,0),(.476,.275,4.8),(.55,.724,4.9),
                      (.620,.878,0),(.755,.35,-5.4),(.846,-.071,-3.2),(.936,-.274,0),(1,-.222,1.5)),t)
        swing=((.61,-.557,0),(.705,-.303,3.45),(.81,.102,3.39),(.934,.392,0))
        lift=((.626,.034,.56),(.732,.073,0),(.851,.056,-.13),(.942,.036,-.56))
    last=hit-stride*duration
    if t<=duration:
        return hit-stride*t, pitch, 0.
    step=spline(((duration,last,-stride), *swing,(1,hit,-stride)),t)
    gap=spline(((duration,0,0), *lift,(1,0,0)),t)
    return step,pitch,gap


def q(axis,angle):
    return Quaternion(axis,angle)


class Pose:
    """用绝对朝向瞄准各段肢体，按父关节位姿反解局部旋转。不会缩放骨骼。"""
    def __init__(self, root):
        self.points={'Hips':root}
        self.rotation={}
        self.local={}
        self.shortfall=0.

    def head(self, joint):
        if joint not in self.points:
            parent=JOINTS[joint][0]
            self.points[joint]=self.head(parent)+self.rotation[parent]@(PIVOTS[joint]-PIVOTS[parent])
        return self.points[joint]

    def orient(self,joint,world):
        parent=JOINTS[joint][0]
        self.rotation[joint]=world.normalized()
        self.local[joint]=self.rotation[parent].inverted() @ world if parent else world
        self.head(joint)

    def aim(self,name,child,direction):
        self.orient(name,(PIVOTS[child]-PIVOTS[name]).rotation_difference(direction.normalized()))

    def leg(self,side,sign,ankle,pitch,flare):
        top,knee,foot=(part+'.'+side for part in ('Thigh','Shin','Shoe'))
        a=(PIVOTS[knee]-PIVOTS[top]).length
        b=(PIVOTS[foot]-PIVOTS[knee]).length
        delta=ankle-self.head(top)
        self.shortfall=max(self.shortfall,delta.length-a-b+.00075)
        length=min(delta.length,a+b-.00075)
        axis=delta.normalized()
        h=(a*a-b*b+length*length)/(2*length)
        # 屈膝平面朝向略微外转的鞋尖，左右膝不交叉。
        pole=FRONT+.094*sign*X
        bend=(pole-axis*pole.dot(axis)).normalized()
        femur=axis*h+sqrt(max(0.,a*a-h*h))*bend
        self.aim(top,knee,femur)
        self.aim(knee,foot,axis*length-femur)
        self.orient(foot,q(Z,flare*sign) @ q(X,pitch))

    def arm(self,side,sign,swing,elbow,spread,inward,curl):
        top,lower,wrist,fingers,tips=(part+'.'+side for part in ('UpperArm','LowerArm','Hand','Fingers','Tips'))
        self.aim(top,lower,Vector((spread*sign,-sin(swing),-cos(swing))))
        fore=swing+elbow
        # 先绕横轴屈肘再向内收，保持手掌相对躯干的侧向朝向。
        flex=q(Z,-sign*inward) @ q(X,-fore)
        self.orient(lower,flex @ (PIVOTS[wrist]-PIVOTS[lower]).rotation_difference(-Z))
        palm=flex @ q(X,.10) @ q(Y,sign*.10)
        self.orient(wrist,palm)
        self.orient(fingers,palm @ q(Y,sign*curl))
        self.orient(tips,palm @ q(Y,sign*(curl*1.8+.10)))


def pose(clip,t,soles):
    angle=2*pi*t
    walk,run=clip=='Walk',clip=='Run'
    jump=clip in ('Jump','Leap left','Leap right')
    land=clip=='Land'
    lead=1 if clip=='Leap left' else -1 if clip=='Leap right' else 0
    arc=sin(pi*t)**1.25 if jump or land else 0.
    height=-.014+.0035*sin(angle)
    sway=.012+.007*sin(angle)
    lean=.021+.006*sin(angle)
    tilt=-.024-.012*sin(angle)
    hip=-.061+.008*cos(angle)
    shoulders=.056+.024*cos(angle)
    bounce=.01*sin(angle)
    if walk:
        height=-.033-.022*cos(2*angle+.34)
        sway=.027*sin(angle-.08)
        hip=-.123*cos(angle-.07)
        tilt=-.039*sin(angle-.21)
        lean=.074+.012*cos(2*angle+.38)
        shoulders=.142*cos(angle-.12)
        bounce=.021*cos(2*angle-.52)
    elif run:
        height=-.054-.044*cos(2*angle-1.22)
        sway=.016*sin(angle+.74)
        hip=-.166*cos(angle+.86)
        tilt=-.058*sin(angle+.76)
        lean=.253+.026*cos(2*angle-1.3)
        shoulders=.207*cos(angle+.59)
        bounce=.056*cos(2*angle+.14)
    elif jump or land:
        height=-.034-(.179 if land else .087)*arc
        hip=-.17*lead*arc
        sway=.017*lead*arc
        lean=.075+(.43 if land else .135)*arc
        tilt=-.031*lead*arc
        shoulders=.192*lead*arc
        bounce=arc*.047
    root=PIVOTS['Hips']+X*sway+Z*height
    p=Pose(root)
    # 骨盆与肩带反向旋转，腰部将前倾分散到腹部和胸腔，头部视线较稳。
    p.orient('Hips',q(Z,hip) @ q(Y,tilt) @ q(X,.24*lean))
    p.orient('Spine',q(Z,.38*hip+.38*shoulders) @ q(Y,-.12*tilt) @ q(X,.81*lean))
    chest=q(X,lean) @ q(Y,-.59*tilt) @ q(Z,shoulders)
    p.orient('Chest',chest)
    p.orient('Head',q(Z,.15*shoulders) @ q(Y,-.18*tilt) @ q(X,.26*lean+.012*cos(angle)))
    p.orient('Pack',chest @ q(X,bounce) @ q(Y,.32*tilt))
    for side,sign in SIDES:
        phase=(t+(0 if side=='L' else .5))%1.
        a=2*pi*phase
        foot='Shoe.'+side
        x=.104*sign
        f=.067*sign
        pitch=gap=0.
        flare=.108
        if walk or run:
            f,pitch,gap=target(phase,run)
            # 以实际鞋底最低点求踝高，绕跟或前掌转动时补偿踝部水平位移。
            pivot=.169 if pitch>0 else -.044
            f+=pivot*(1.-cos(pitch))+.082*sin(pitch)
            x=sign*((.041 if run else .060)+(.035 if run else .019)*max(0.,-sin(a+.08))**2)
            flare=.034 if run else .075
        elif jump:
            f=(-.155+.381*sign*lead)*arc
            gap=(.237+.074*sign*lead)*arc
            pitch=(.31-.27*sign*lead)*arc
        elif land:
            x=.112*sign
        z=gap+max(-dy*sin(pitch)-dz*cos(pitch) for dy,dz in soles[side])
        p.leg(side,sign,Vector((x,-f,z)),pitch,flare)
        if walk:
            c=cos(a-.11)
            p.arm(side,sign,-.451*c-.143,.352-.159*c,.13,.074-.070*c,.47)
        elif run:
            c=cos(a+.71)
            p.arm(side,sign,-.823*c-.253,1.499-.128*cos(a+.47),.169,.218-.125*c,1.02)
        elif jump:
            p.arm(side,sign,(.54-1.0*lead*sign)*arc if lead else 1.11*arc,
                  .41+.54*arc,.21+.127*arc,.091,.41)
        elif land:
            p.arm(side,sign,-.75*arc,.31+.24*arc,.21+.22*arc,.03,.35)
        else:
            p.arm(side,sign,-.145+.049*sin(a)-.068*sign,.298+.023*cos(a),.147,.023,.394)
    return p
