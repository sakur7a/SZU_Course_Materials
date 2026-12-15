#pragma once
// 天人广场“天地人和”。形态参考校方南馆照片，尺寸和喷泉运行参数为场景估计。
// 本地 Y=0 对应广场中心的地形高程 + 0.15 m。保留原来半径 8 m 的环形行走面。
namespace tianren {
using glm::vec2;
using glm::vec3;
using glm::mat4;
using V=std::vector<Vertex>;
constexpr float waterY=.356f;
constexpr float spindleHeight=2.93f;
constexpr int jets=8;
inline vec3 radial(float a){return vec3(std::cos(a),0,std::sin(a));}
inline void face(V& v,vec3 a,vec3 b,vec3 c,vec3 d,vec3 n,float u=1,float t=1){
    vertex(v,a,n,0,0);vertex(v,b,n,u,0);vertex(v,c,n,u,t);
    vertex(v,a,n,0,0);vertex(v,c,n,u,t);vertex(v,d,n,0,t);
}

// 用带倒角的矩形截面扫掠金属环。切向 U 沿环周，V 横跨拉丝方向。
inline V band(float radius,float halfWidth,float halfDepth,float bevel,int sections=192){
    V v;
    const float r=halfWidth,z=halfDepth,b=bevel;
    const vec2 p[]={{r-b,z},{-r+b,z},{-r,z-b},{-r,-z+b},{-r+b,-z},{r-b,-z},{r,-z+b},{r,z-b}};
    for(int i=0;i<sections;++i){
        const float a=i*2*PI/sections,c=(i+1)*2*PI/sections;
        vec3 plane[2]={{std::cos(a),std::sin(a),0},{std::cos(c),std::sin(c),0}};
        for(int j=0;j<8;++j){
            const vec2 start=p[j],end=p[(j+1)%8];
            vec2 normal=glm::normalize(vec2(end.y-start.y,start.x-end.x));
            for(int k:{0,1,2,0,2,3}){
                int q=k==1||k==2;
                vec2 pt=k>=2?end:start;
                vec3 n=plane[q]*normal.x+vec3(0,0,normal.y);
                vertex(v,plane[q]*(radius+pt.x)+vec3(0,0,pt.y),n,
                       (i+q)*12.f/sections,k>=2?1.f:0.f);
            }
        }
    }
    return v;
}

// 三层方座与收边采用单独的棱面。立面在着色器中按世界米制坐标铺黑花岗岩。
inline V plinth(){
    V v;
    auto tier=[&](float width,float bottom,float top){
        const float b=.025f;
        float radii[]={width-b,width,width,width-b};
        float y[]={bottom,bottom+b,top-b,top};
        for(int side=0;side<4;++side){
            vec3 n=radial(PI*.25f+side*PI*.5f),axis(-n.z,0,n.x);
            auto corner=[&](int i,int s){return (n+float(s)*axis)*radii[i]+vec3(0,y[i],0);};
            for(int j=0;j<3;++j){
                vec3 norm=glm::normalize(n+vec3(0,j-1.f,0));
                face(v,corner(j,-1),corner(j,1),corner(j+1,1),corner(j+1,-1),norm);
            }
            vertex(v,vec3(0,top,0),{0,1,0},0,0);
            vertex(v,corner(3,1),{0,1,0},1,0);vertex(v,corner(3,-1),{0,1,0},0,1);
        }
    };
    tier(1.02f,.21f,.551f);tier(.856f,.55f,.75f);tier(.694f,.75f,.954f);
    return v;
}

// 浅色池沿和放射形分块。侧面压入原座墙，保留原碰撞面，板顶与行走面相差 4 mm。
inline V masonry(bool coping){
    V v;
    const int pieces=coping?48:64;
    const int rows=coping?1:5;
    for(int row=0;row<rows;++row)for(int j=0;j<pieces;++j){
        float in=coping?3.247f:3.49f+row*.896f;
        float out=coping?3.516f:in+.890f;
        float h=coping?.463f:.124f;
        for(int part=0;part<4;++part){
            float a=(j+part*.25f)*2*PI/pieces+.00064f;
            float b=(j+(part+1)*.25f)*2*PI/pieces-.00064f;
            if(part)a-=.00064f;
            if(part<3)b+=.00064f;
            vec3 u=radial(a),w=radial(b),up(0,1,0);
            face(v,u*in+up*h,w*in+up*h,w*out+up*h,u*out+up*h,up);
            if(!coping)continue;
            vec3 n=glm::normalize(u+w);
            face(v,u*out+up*h,w*out+up*h,w*(out+.012f)+up*(h-.014f),u*(out+.012f)+up*(h-.014f),glm::normalize(n+up));
            face(v,u*(out+.012f)+up*.449f,w*(out+.012f)+up*.449f,w*(out+.012f)+up*.38f,u*(out+.012f)+up*.38f,n);
            face(v,u*in+up*h,w*in+up*h,w*in+up*.19f,u*in+up*.19f,-n);
        }
    }
    return v;
}
inline V fan(){
    V v;
    for(int j=0;j<160;++j){
        vec3 a=radial(j*PI/80)*3.26f,b=radial((j+1)*PI/80)*3.26f;
        for(vec3 p:{vec3(0),b,a})vertex(v,p+vec3(0,waterY,0),{0,1,0},p.x,p.z);
    }
    return v;
}

// 八个朝向池心的楔形喷座。喷嘴高度与水柱的发射点使用同一个参数。
inline V spouts(){
    V v;
    for(int i=0;i<jets;++i){
        const float a=2*PI*i/jets;
        vec3 d=radial(a),x(-d.z,0,d.x),up(0,1,0);
        auto p=[&](float u,float r,float h){return x*u+d*r+up*h;};
        for(int sign:{-1,1}){
            float u=.095f*sign;
            face(v,p(u,2.51f,.29f),p(u,2.92f,.29f),p(u,2.85f,.475f),p(u,2.69f,.59f),x*float(sign));
        }
        face(v,p(-.095f,2.51f,.29f),p(.095f,2.51f,.29f),p(.095f,2.69f,.59f),p(-.095f,2.69f,.59f),glm::normalize(-d+.60f*up));
        face(v,p(-.095f,2.69f,.59f),p(.095f,2.69f,.59f),p(.095f,2.85f,.475f),p(-.095f,2.85f,.475f),glm::normalize(up+.72f*d));
        face(v,p(-.095f,2.85f,.475f),p(.095f,2.85f,.475f),p(.095f,2.92f,.29f),p(-.095f,2.92f,.29f),d);
        // 喷口沿抛物线起始切线倾斜，法兰、渐缩接头与出水孔共用同一轴线。
        const vec3 origin=p(0,2.7f,.572f);
        const vec3 axis=glm::normalize(-1.21f*d+5.184f*up);
        const vec3 y=glm::normalize(glm::cross(axis,x));
        const vec2 profile[]={{.043f,-.026f},{.043f,.018f},{.029f,.018f},{.022f,.057f},
                              {.026f,.057f},{.026f,.067f},{.014f,.067f}};
        for(int j=0;j<16;++j){
            auto dir=[&](int k){return x*std::cos(k*PI/8)+y*std::sin(k*PI/8);};
            for(int k=0;k<6;++k){
                const vec2 low=profile[k],high=profile[k+1];
                auto ring=[&](vec2 q,int s){return origin+dir(s)*q.x+axis*q.y;};
                const vec3 n=glm::normalize((high.y-low.y)*glm::normalize(dir(j)+dir(j+1))+(low.x-high.x)*axis);
                face(v,ring(low,j),ring(low,j+1),ring(high,j+1),ring(high,j),n);
            }
        }
    }
    return v;
}
inline V streams(){
    V v;
    for(int i=0;i<jets;++i){
        const float angle=2*PI*i/jets;
        vec3 d=radial(angle),x(-d.z,0,d.x),up(0,1,0);
        // 一条水柱使用同一飞行时间，水平匀速，竖直方向受重力。落点在方座外侧。
        auto point=[&](float t){return d*(2.70f-1.21f*t)+up*(.572f+(waterY-.572f)*t+5.40f*t*(1-t));};
        for(int j=0;j<48;++j)for(int s=0;s<7;++s){
            for(int k:{0,1,2,0,2,3}){
                float t=(j+(k==1||k==2?1:0))/48.f;
                vec3 tangent=glm::normalize(point(t+.002f)-point(t-.002f));
                float a=2.f*PI*(s+(k>=2?1:0))/7.f;
                vec3 n=std::cos(a)*x+std::sin(a)*glm::cross(tangent,x);
                float r=.0145f+.0048f*std::sin(t*PI);
                vertex(v,point(t)+n*r,n,t,i/8.f);
            }
        }
    }
    return v;
}
inline V spray(){
    V v;
    // 水滴由独立小八面体组成。两个 UV 分量保存出生相位和喷嘴编号，动画在顶点着色器中求解。
    for(int i=0;i<jets*128;++i){
        float seed=std::fmod((i+.5f)*.618034f,1.f);
        float size=.004f+.010f*std::fmod(i*.754878f,1.f);
        for(int j=0;j<4;++j)for(int side:{-1,1}){
            vec3 a=radial(j*PI*.5f),b=radial((j+1)*PI*.5f),pole(0,side,0);
            for(vec3 p:{a,b,pole})vertex(v,p*vec3(size,1.48f*size,size),p,seed,float(i%jets));
        }
    }
    return v;
}

// 父子矩阵同时供主画面、镜像、阴影和单元测试使用。按键只修改转台角度。
struct Frames {
    mat4 pedestal,rotor,meridian,equator,tilted,axle;
    Frames(const mat4& plaza,float yaw):
        pedestal(glm::translate(plaza,vec3(0,.954f,0))),
        rotor(glm::rotate(pedestal,glm::radians(yaw),vec3(0,1,0))),
        meridian(glm::translate(rotor,vec3(0,spindleHeight-.954f,0))),
        equator(glm::rotate(meridian,PI*.5f,vec3(1,0,0))),
        tilted(glm::rotate(equator,glm::radians(23.5f),vec3(1,0,0))),
        axle(glm::translate(tilted,vec3(1.267f,0,0))) {}
};
struct Fountain {
    Mesh hoop,thin,equator,inner,stone,cap,paving,jetsMesh,spoutsMesh,drops;
    Fountain():hoop(campus::PreparedMesh(band(1.564f,.112f,.064f,.015f))),
        thin(campus::PreparedMesh(band(1.565f,.047f,.042f,.009f))),
        equator(campus::PreparedMesh(band(1.46f,.074f,.041f,.009f))),
        inner(campus::PreparedMesh(band(1.229f,.064f,.040f,.009f))),
        stone(plinth()),cap(masonry(true)),paving(masonry(false)),
        jetsMesh(campus::PreparedMesh(streams())),spoutsMesh(spouts()),drops(spray()) {}
};
} // namespace tianren
