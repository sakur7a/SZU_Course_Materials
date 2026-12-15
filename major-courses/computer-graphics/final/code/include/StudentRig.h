#pragma once
#include "AvatarMotion.h"

// SZA3 保存一份绑定网格、关节父子关系、根节点位移和局部四元数。
// 相比按帧展开网格，运行时可以在关节空间混合动作，转身时也不必重算动画素材。
class StudentRig {
    enum Clip { Idle, Walk, Run, Jump, LeapLeft, LeapRight, Land, ClipCount };
    enum { MaxBones=48, Spine=1 };
    struct Bone { int32_t parent; glm::vec3 bind; };
    struct Skin { Vertex rest; uint16_t a,b; float weight; };
    struct Span { unsigned first,count; };
    struct Key {
        glm::vec3 root;
        float clearance;
        std::array<glm::quat,MaxBones> local;
    };
    struct Motor {
        glm::quat real,dual;
        glm::vec3 transform(glm::vec3 p) const {
            const glm::quat offset=dual*glm::conjugate(real);
            return real*p+2.f*glm::vec3(offset.x,offset.y,offset.z);
        }
    };
    std::vector<Bone> joints;
    std::vector<Skin> vertices;
    std::vector<uint16_t> triangles;
    std::array<Span,ClipCount> clips;
    std::vector<Key> keys;

    static void check(bool valid,const char* what) {
        if(!valid)throw std::runtime_error(std::string("Student rig: ")+what);
    }
    static bool finite(glm::vec3 v) {return std::isfinite(v.x+v.y+v.z);}
    void load() {
        static_assert(sizeof(Bone)==16 && sizeof(Skin)==40,"Unexpected student vertex layout");
        campus::Input in("assets/avatar/student.sza",std::ios::binary);
        auto read=[&](void* p,size_t n){
            if(!in.read(static_cast<char*>(p),std::streamsize(n)))check(false,"incomplete file");
        };
        char magic[4];
        uint32_t counts[3+ClipCount];
        float strides[2];
        read(magic,sizeof(magic));read(counts,sizeof(counts));read(strides,sizeof(strides));
        check(!std::memcmp(magic,"SZA3",4) && counts[0]>0 && counts[0]<=65535 &&
              counts[1]>0 && counts[1]%3==0 && counts[1]<=300000 &&
              counts[2]>Spine && counts[2]<=MaxBones,"header");
        check(strides[0]==AvatarMotion::walkStride() && strides[1]==AvatarMotion::runStride(),"stride mismatch");
        unsigned total=0;
        for(size_t i=0;i<ClipCount;++i){
            check(counts[3+i]>=2 && counts[3+i]<=256,"clip duration");
            clips[i]={total,counts[3+i]};
            total+=clips[i].count;
        }
        joints.resize(counts[2]);
        read(joints.data(),joints.size()*sizeof(Bone));
        for(size_t k=0;k<joints.size();++k){
            const Bone& b=joints[k];
            check(finite(b.bind) && (k==0?b.parent==-1:b.parent>=0 && b.parent<int(k)),"joint hierarchy");
        }
        vertices.resize(counts[0]);
        read(vertices.data(),vertices.size()*sizeof(Skin));
        for(const Skin& v:vertices){
            check(v.a<joints.size() && v.b<joints.size() && v.weight>=0 && v.weight<=1,"joint weights");
            check(finite(v.rest.p) && std::abs(glm::dot(v.rest.n,v.rest.n)-1.f)<.001f &&
                  std::isfinite(v.rest.uv.x+v.rest.uv.y),"bind vertex");
        }
        triangles.resize(counts[1]);
        read(triangles.data(),triangles.size()*sizeof(uint16_t));
        for(auto index:triangles)check(index<vertices.size(),"vertex index");
        keys.resize(total);
        for(Key& key:keys){
            read(&key.root,sizeof(key.root));
            read(&key.clearance,sizeof(float));
            check(finite(key.root)&&key.clearance>=0.f&&key.clearance<.4f,"root motion");
            // 文件统一 wxyz，避免依赖 GLM 编译开关决定的分量顺序。
            for(size_t j=0;j<joints.size();++j) {
                float wxyz[4];read(wxyz,sizeof(wxyz));
                key.local[j]=glm::quat(wxyz[0],wxyz[1],wxyz[2],wxyz[3]);
                check(std::abs(glm::dot(key.local[j],key.local[j])-1.f)<.001f,"rotation");
            }
        }
        check(in.peek()==std::char_traits<char>::eof(),"extra data");
    }

    // 旋转沿最短弧插值。循环跨过相位 1 时直接接回起始帧。
    void mixClip(Key& dst,Clip clip,float phase,float weight,bool loop=false) const {
        if(weight<=0.f)return;
        const Span& span=clips[clip];
        const float u=loop?(phase-std::floor(phase))*span.count:
            glm::clamp(phase,0.f,1.f)*(span.count-1);
        const unsigned k=std::min(unsigned(u),span.count-1);
        const Key& a=keys[span.first+k];
        const Key& b=keys[span.first+(loop?(k+1)%span.count:std::min(k+1,span.count-1))];
        const glm::vec3 p=glm::mix(a.root,b.root,u-k);
        const float lift=glm::mix(a.clearance,b.clearance,u-k);
        dst.root=weight>=1.f?p:glm::mix(dst.root,p,weight);
        dst.clearance=weight>=1.f?lift:glm::mix(dst.clearance,lift,weight);
        for(size_t j=0;j<joints.size();++j){
            const auto rot=glm::slerp(a.local[j],b.local[j],u-k);
            dst.local[j]=weight>=1.f?rot:glm::slerp(dst.local[j],rot,weight);
        }
    }

    // 每个关节先沿父子链计算世界姿态，再减去绑定姿态。双四元数混合避免屈肘、屈膝时袖管收瘪。
    static Motor interpolate(const Motor& a,const Motor& b,float t){
        if(t<=0.f)return a;
        if(t>=1.f)return b;
        const float sign=glm::dot(a.real,b.real)<0?-1.f:1.f;
        const auto r=(1.f-t)*a.real+(t*sign)*b.real;
        const auto d=(1.f-t)*a.dual+(t*sign)*b.dual;
        const float inv=glm::inversesqrt(glm::dot(r,r));
        return {r*inv,d*inv};
    }
    void deform(const Key& pose,std::vector<Vertex>& out)const{
        std::array<Motor,MaxBones> palette;
        std::array<glm::vec3,MaxBones> pivot;
        for(size_t i=0;i<joints.size();++i){
            const Bone& bone=joints[i];
            const int parent=bone.parent;
            const glm::quat orientation=glm::normalize(i?palette[parent].real*pose.local[i]:pose.local[i]);
            pivot[i]=i?pivot[parent]+palette[parent].real*(bone.bind-joints[parent].bind):pose.root;
            const glm::vec3 translation=pivot[i]-orientation*bone.bind;
            palette[i]={orientation,.5f*glm::quat(0.f,translation)*orientation};
        }
        float bottom=10.f;
        for(size_t i=0;i<vertices.size();++i){
            const Skin& v=vertices[i];
            const Motor bone=interpolate(palette[v.a],palette[v.b],v.weight);
            out[i].p=bone.transform(v.rest.p);
            out[i].n=bone.real*v.rest.n;
            bottom=std::min(bottom,out[i].p.y);
        }
        // 混合两种步态时也让鞋底与路面吻合，保留跑步腾空期及跳跃收腿的真实离地量。
        const float correction=pose.clearance-bottom;
        for(auto& v:out)v.p.y+=correction;
    }
public:
    StudentRig(){load();}
    std::vector<Vertex> bindMesh()const{
        std::vector<Vertex> result;
        result.reserve(vertices.size());
        for(const auto& v:vertices)result.push_back(v.rest);
        return result;
    }
    const std::vector<uint16_t>& indices()const{return triangles;}

    void sample(float idle,float phase,float moving,const AvatarMotion& m,std::vector<Vertex>& out)const{
        Key pose{};
        if(moving<=0.f)mixClip(pose,Idle,idle,1.f,true);
        else{
            if(m.runBlend<1.f)mixClip(pose,Walk,phase,1.f,true);
            mixClip(pose,Run,phase,m.runBlend,true);
            mixClip(pose,Idle,idle,1.f-glm::smoothstep(0.f,1.f,moving),true);
        }
        if(m.airborne){
            const auto action=m.lead>0?LeapLeft:m.lead<0?LeapRight:Jump;
            const float lift=glm::smoothstep(0.f,.14f,m.jumpPhase);
            const float advance=moving*(1.f-glm::smoothstep(.005f,.148f,m.untilLanding()));
            mixClip(pose,action,m.jumpPhase,lift*(1.f-advance));
        }else if(m.landingTime<AvatarMotion::recovery()){
            const float u=m.landingTime/AvatarMotion::recovery();
            // 原地跳双脚缓冲。跑跳只让上身吸收冲击，双脚继续按里程交替支撑。
            mixClip(pose,Land,u,(1.f-moving)*(1.f-glm::smoothstep(.24f,.98f,u)));
            const float pressure=.104f*std::sin(PI*u)*moving;
            pose.local[Spine]=glm::angleAxis(pressure,glm::vec3(1,0,0))*pose.local[Spine];
        }
        // 转弯时躯干向内侧倾斜。腰以下保持脚底接触，避免镜头也随角色晃动。
        if(std::abs(m.bank)>.0001f)pose.local[Spine]=glm::angleAxis(m.bank,glm::vec3(0,0,1))*pose.local[Spine];
        deform(pose,out);
    }
    void checkClips()const{
        auto out=bindMesh();
        float maxFlight=0.f;
        for(size_t k=0;k<keys.size();++k){
            const auto& key=keys[k];
            deform(key,out);
            float low=10.f,high=-10.f;
            for(const auto& v:out){
                check(finite(v.p)&&std::abs(glm::dot(v.n,v.n)-1.f)<.001f,"skin vertex");
                low=std::min(low,v.p.y);high=std::max(high,v.p.y);
            }
            check(low>=-.0001f&&low<.35f&&high>1.24f&&high<2.f,"pose bounds");
            if(k<clips[Run].first)check(low<.001f,"walk foot support");
            else if(k<clips[Jump].first)maxFlight=std::max(maxFlight,low);
        }
        check(maxFlight>.03f,"no flight in run");
        std::cout<<"Student rig: "<<joints.size()<<" joints, "<<ClipCount<<" clips, "
                 <<keys.size()<<" keys, "<<vertices.size()<<" vertices, "<<triangles.size()/3<<" triangles.\n";
    }
};
