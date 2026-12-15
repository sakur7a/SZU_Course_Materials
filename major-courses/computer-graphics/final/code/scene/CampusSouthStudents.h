#pragma once
// 南区的学生沿门廊与楼前的步道活动。几个人共用一套骨架和三份姿态，
// 先按路程采样，再把同一帧的姿态交给普通绘制、主光与局部灯光的阴影通道。
namespace zhili {
class Students {
    struct Actor {
        glm::vec3 foot,tint;
        float yaw,height;
        int pose;
    };
    struct Poses {
        StudentRig rig;
        std::vector<Vertex> buffer;
        std::unique_ptr<Mesh> mesh[3];
        int sample=-1;
        Poses():buffer(rig.bindMesh()){
            for(auto& m:mesh)m.reset(new Mesh(buffer,rig.indices()));
        }
        void prepare(int tick){
            if(tick==sample)return;
            sample=tick;
            const float seconds=tick/30.f;
            for(int k=0;k<3;++k){
                const float phase=seconds*1.32f/AvatarMotion::walkStride()+.46f*(k-1);
                rig.sample(seconds/2.85f,phase-std::floor(phase),k==0?0.f:1.f,AvatarMotion{},buffer);
                glBindBuffer(GL_ARRAY_BUFFER,mesh[k]->vbo);
                glBufferSubData(GL_ARRAY_BUFFER,0,buffer.size()*sizeof(Vertex),buffer.data());
            }
        }
    };
    std::unique_ptr<Poses> poses;
    std::vector<Actor> actors;
    // 返回沿两条直线和两端半圆匀速行走的坐标与切向角，转身时保持脚步节奏。
    static glm::vec3 path(float d,float length,float radius){
        const float arc=PI*radius;
        d=std::fmod(d,2.f*(length+arc));
        if(d<length)return {d,-radius,0.f};
        d-=length;
        if(d<arc){
            const float a=d/radius;
            return {length+radius*std::sin(a),-radius*std::cos(a),a};
        }
        d-=arc;
        if(d<length)return {length-d,radius,PI};
        const float a=(d-length)/radius;
        return {-radius*std::sin(a),radius*std::cos(a),PI+a};
    }
public:
    void update(float seconds,glm::vec3 eye,const TerrainHeights& terrain,const WalkSurfaces& walking){
        actors.clear();
        if(eye.y>67.f||eye.x<30.f||eye.x>480.f||eye.z<204.f||eye.z>642.f)return;
        const int tick=static_cast<int>(seconds*30.f+.001f);
        const float time=tick/30.f;
        const glm::vec2 gate(192.8939f,394.8186f),court(309.25324f,438.34476f);
        const glm::vec2 west=glm::normalize(glm::vec2(.745f,-.667f));
        const glm::vec2 east=glm::normalize(glm::vec2(26.55324f,47.188548f));
        auto add=[&](bool atGate,float u,float v,float angle,float scale,int pose,glm::vec3 tint){
            const glm::vec2 axis=atGate?west:east;
            glm::vec2 at=(atGate?gate:court)+u*axis+v*glm::vec2(-axis.y,axis.x);
            const float ground=terrain.at(at.x,at.y);
            const float foot=walking.at(at.x,at.y,ground,ground);
            const glm::vec3 p(at.x,foot+.008f,at.y);
            if(glm::distance(p,eye)>180.f)return;
            actors.push_back({p,tint,90.f-glm::degrees(std::atan2(axis.y,axis.x)+angle),scale,pose});
        };
        // 在灯柱内侧和岗亭旁停留，避开正中的车道、无障碍入口和楼梯。
        add(true,3.92f,6.88f,2.68f,1.01f,0,{.19f,.25f,.28f});
        add(true,3.01f,7.32f,-.48f,.956f,0,{.86f,.75f,.54f});
        add(true,-9.13f,2.32f,.51f,.97f,0,{.33f,.43f,.64f});
        add(true,13.12f,1.91f,-1.79f,1.036f,0,{.23f,.49f,.44f});
        add(false,21.57f,9.54f,2.71f,1.01f,0,{.31f,.42f,.72f});
        add(false,20.52f,9.79f,-.28f,.939f,0,{.23f,.17f,.24f});
        auto walk=[&](bool gateWay,float offset,int pose,glm::vec3 tint){
            const float scale=pose==1?1.f:.95f;
            auto t=path(offset+1.32f*scale*time,gateWay?26.f:17.4f,gateWay?.756f:.53f);
            add(gateWay,(gateWay?-13.f:2.25f)+t.x,(gateWay?9.09f:11.27f)+t.y,t.z,scale,pose,tint);
        };
        walk(true,5.71f,1,{.86f,.97f,.94f});
        walk(true,34.86f,2,{.51f,.23f,.16f});
        walk(false,2.81f,2,{.23f,.28f,.31f});
        walk(false,26.41f,1,{.99f,.88f,.78f});
        if(actors.empty())return;
        if(!poses)poses.reset(new Poses());
        poses->prepare(tick);
    }
    bool nearLamp(glm::vec3 lamp,float radius)const{
        for(const auto& a:actors)if(glm::distance(a.foot,lamp)<radius+1.f)return true;
        return false;
    }
    template<class R> void draw(R& renderer)const{
        for(const Actor& a:actors){
            glm::mat4 m=glm::translate(glm::mat4(1.f),a.foot);
            if(!visibleVolume.intersects({-.74f,0.f,-.74f},{.74f,2.f,.74f},m))continue;
            m=glm::rotate(m,glm::radians(a.yaw),glm::vec3(0,1,0));
            renderer.draw(*poses->mesh[a.pose],glm::scale(m,glm::vec3(a.height)),AVATAR_PALETTE,a.tint,glm::vec2(1),SOUTH_STUDENT);
        }
    }
};
} // namespace zhili
