#pragma once

namespace locomotion {
inline float approach(float x,float target,float maxDelta) {
    return x+glm::clamp(target-x,-maxDelta,maxDelta);
}

inline void place(State& s,const TerrainHeights& terrain,const WalkSurfaces& walking) {
    float ground=terrain.at(s.position.x,s.position.z);
    if (s.avatar && s.position.y-ground>120.f) {
        beginAvatarVisit(s);
        ground=terrain.at(s.position.x,s.position.z);
    }
    const bool queued=s.motion.requested;
    s.motion=AvatarMotion{};
    s.motion.requested=queued;
    s.motion.support=walking.at(s.position.x,s.position.z,s.position.y-AvatarMotion::eyeHeight(),ground);
    s.position.y=s.motion.support+AvatarMotion::eyeHeight();
    s.avatarYaw=s.yaw;
    if(s.avatar) s.pitch=-15.f;
    s.idleTime=s.gaitPhase=s.walkBlend=0;
    s.avatarCameraY=s.position.y;
    s.avatarPlaced=true;
}

// 水平方向先检查整段，再尝试沿障碍滑动。空中用实际脚底扫掠，选层仍以最近的支撑面为准。
inline bool tryTravel(State& s,const TerrainHeights& terrain,const WalkSurfaces& walking,
                      const glm::vec2& shift,float airFoot) {
    auto& m=s.motion;
    const float x=glm::clamp(s.position.x+shift.x,terrain.x0+1,terrain.x1-1);
    const float z=glm::clamp(s.position.z+shift.y,terrain.z0+1,terrain.z1-1);
    if (x==s.position.x && z==s.position.z) return false;
    const float next=walking.at(x,z,m.support,terrain.at(x,z));
    if (m.airborne) {
        // 可从矮台跳下，不让一步跨离桥面时直接跌到相隔多层的下层道路。
        if (next<m.takeoff-1.35f || next>std::max(m.support,airFoot)+.06f) return false;
        if (walking.overhead(x,z,next)<airFoot+1.76f) return false;
    } else if (next>m.support+.34f || next<m.support-.43f) return false;
    const glm::vec3 from(s.position.x,s.position.y-AvatarMotion::eyeHeight(),s.position.z);
    const glm::vec3 to(x,m.airborne?std::max(next,airFoot):next,z);
    if (walking.blocksAvatar(from,to)) return false;
    // 围栏网格有的只存了矮基座。起跳时沿脚下那层再扫一次，避免从校界穿出。
    if (m.airborne && walking.blocksAvatar({from.x,m.support,from.z},{x,next,z},true)) return false;
    s.position.x=x;
    s.position.z=z;
    m.support=next;
    return true;
}

inline void step(State& s,const TerrainHeights& terrain,const WalkSurfaces& walking,
                 float dt,const glm::vec2& dir,bool sprint,glm::vec2& remainder) {
    auto& m=s.motion;
    const bool moving=glm::dot(dir,dir)>.01f;
    const float walk=s.avatar?AvatarMotion::walkSpeed():std::min(6.f,s.speed);
    const float run=s.avatar?AvatarMotion::runSpeed():std::min(12.f,2.5f*s.speed);
    m.runBlend=approach(m.runBlend,moving && sprint?1.f:0.f,dt*(sprint?6.f:8.f));
    const glm::vec2 wish=dir*glm::mix(walk,run,m.runBlend);
    if (!m.airborne) {
        m.velocity=wish;
        if (m.requested) {
            // 起跳后只由重力改变竖直速度。上层平台较低时限制起跳速度。
            const float room=walking.overhead(s.position.x,s.position.z,m.support)-m.support-1.76f;
            if (room>.06f) {
                m.launchSpeed=std::min(AvatarMotion::jumpSpeed(),std::sqrt(2*AvatarMotion::gravity()*room));
                m.airborne=true;
                m.takeoff=m.support;
                m.flightTime=m.peakLift=0;
                m.lead=moving ? (std::cos(2*PI*s.gaitPhase)>=0 ? 1 : -1) : 0;
                ++m.jumpCount;
            }
        }
    } else if (moving) {
        // 在空中只给予有限转向能力，松开按键时保留惯性。
        const glm::vec2 delta=wish-m.velocity;
        m.velocity+=delta*std::min(1.f,dt*9.f/std::max(.0001f,glm::length(delta)));
    } else {
        m.velocity*=std::exp(-.48f*dt);
    }
    m.requested=false;
    const glm::vec2 start(s.position.x,s.position.z);
    if (m.airborne) m.flightTime+=dt;
    const float airFoot=m.airborne?m.flightHeight(m.flightTime):m.support;
    // 在几百米的世界坐标上反复加短位移会累积舍入误差。下一步补回余量，
    // 碰撞时则清空余量，不把被墙挡住的移动留到以后。
    const glm::vec2 shift=m.velocity*dt+remainder;
    remainder=glm::vec2(0);
    if (glm::length(shift)>1.e-6f && tryTravel(s,terrain,walking,shift,airFoot)) {
        remainder=shift-(glm::vec2(s.position.x,s.position.z)-start);
    } else if (glm::length(shift)>1.e-6f) {
        // 从斜向接近灯杆或墙边时，沿仍能通行的一轴前进，避免两轴都卡死。
        const glm::vec2 dx(shift.x,0),dz(0,shift.y);
        const bool xFirst=std::abs(shift.x)>=std::abs(shift.y);
        if (tryTravel(s,terrain,walking,xFirst?dx:dz,airFoot)) m.velocity[xFirst?1:0]=0;
        else if (tryTravel(s,terrain,walking,xFirst?dz:dx,airFoot)) m.velocity[xFirst?0:1]=0;
        else m.velocity=glm::vec2(0);
    }
    if (m.airborne) {
        m.peakLift=std::max(m.peakLift,airFoot-m.takeoff);
        m.jumpPhase=std::min(1.f,m.flightTime*AvatarMotion::gravity()/(2*m.launchSpeed));
        if (m.verticalSpeed()<=0 && airFoot<=m.support+.00001f) {
            m.airborne=false;
            m.landingTime=0;
            m.jumpPhase=1;
        }
    } else m.landingTime=std::min(1.f,m.landingTime+dt);

    const float lift=m.airborne?std::max(0.f,airFoot-m.support):0.f;
    s.position.y=m.support+AvatarMotion::eyeHeight()+lift;
    const glm::vec2 actual=glm::vec2(s.position.x,s.position.z)-start;
    const float traveled=glm::length(actual);
    float bank=0.f;
    if (traveled>1.e-6f) {
        const float heading=glm::degrees(std::atan2(actual.y,actual.x));
        const float delta=std::remainder(heading-s.avatarYaw,360.0f);
        const float turn=glm::clamp(delta,-640.0f*dt,640.0f*dt);
        s.avatarYaw=std::remainder(s.avatarYaw+turn,360.f);
        // 跑动转向时肩部内倾，低速、小角度和急停时减弱，避免受浮点舍入影响左右抖动。
        if (!m.airborne && std::abs(delta)>.12f)
            bank=glm::clamp(turn/dt/390.f,-1.f,1.f)*glm::mix(.047f,.137f,m.runBlend)*s.walkBlend;
        // 仅采用实际走过的距离。撞到边界时，腿部不再继续踏步。
        const float stride=glm::mix(AvatarMotion::walkStride(),AvatarMotion::runStride(),m.runBlend);
        if ((m.airborne && m.jumpPhase>.36f) || m.landingTime==0.f) {
            // 在腾空姿态完全盖住步态时同步相位。下降时领跳脚提前伸出，着地后直接继续跑。
            const float contact=(m.lead<0 ? .5f : 0.f);
            const float phase=contact-m.untilLanding()*glm::length(m.velocity)/stride;
            s.gaitPhase=phase-std::floor(phase);
        } else {
            s.gaitPhase=std::fmod(s.gaitPhase+traveled/stride,1.0f);
        }
    }
    m.bank=glm::mix(m.bank,bank,1.f-std::exp(-10.f*dt));
    s.walkBlend=approach(s.walkBlend,traveled>1.e-6f?1.f:0.f,(traveled>1.e-6f?8.5f:6.7f)*dt);
    s.idleTime=std::fmod(s.idleTime+dt,60.f);
    // 第三人称镜头只跟随约六成的跳跃高度，台阶抬升仍用时间滤波消抖。
    s.avatarCameraY=glm::mix(s.avatarCameraY,s.position.y-.38f*lift,1.f-std::exp(-14.f*dt));
}
} // namespace locomotion

// 第三人称与贴地相机共用碰撞和落脚判定。更新步长上限让较低帧率下的冲刺也不会穿过薄栏杆。
void moveAvatar(State& s,const TerrainHeights& terrain,const WalkSurfaces& walking,
                float dt,bool w,bool a,bool back,bool d,bool sprint=false) {
    if (!s.avatarPlaced) locomotion::place(s,terrain,walking);
    if (dt<=0) return;
    s.motion.hintAge=std::min(6.f,s.motion.hintAge+dt);
    const float angle=glm::radians(s.yaw);
    const glm::vec2 forward(std::cos(angle),std::sin(angle)), right(-forward.y,forward.x);
    glm::vec2 dir=forward*float(int(w)-int(back))+right*float(int(d)-int(a));
    if (glm::dot(dir,dir)>.01f) dir=glm::normalize(dir);
    const int steps=std::max(1,int(std::ceil(dt*120.f)));
    glm::vec2 remainder(0);
    for(int i=0;i<steps;++i) locomotion::step(s,terrain,walking,dt/steps,dir,sprint,remainder);
}
