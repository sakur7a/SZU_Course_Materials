#pragma once
// 二维底图覆盖以原点为中心的 1700 米正方形。三维场景中 X 向东，Z 向南。
// 显示和鼠标命中共用逻辑像素，投影与片元着色器的反投影互为逆变换。
namespace nav {
struct Compass {
    static constexpr float radius(){return 91.f;}
    static constexpr float fieldRadius(){return 80.f;}
    static constexpr float margin(){return 25.f;}
    static vec2 shortcut(){return vec2(80,80);}
    float zoom=1.f;
    struct View {
        vec2 focus;
        float angle,bearing,meters;
        bool overview;
        vec2 direction(vec2 d) const {
            float s=std::sin(angle),c=std::cos(angle);
            return vec2(-d.x*s+d.y*c,-d.x*c-d.y*s);
        }
        vec2 project(vec2 world)const{return direction(world-focus)*(fieldRadius()/meters);}
    };
    View view(const State& s)const {
        // 第三人称用人物脚下位置，鼠标环绕视角不改变中心。全校高空时显示全图。
        const bool aerial=!s.avatar && !s.groundFollow && s.position.y>=1000.f;
        const float r=(s.avatar||s.groundFollow)?125.f:glm::clamp(110.f+.88f*s.position.y,125.f,650.f);
        const float yaw=glm::radians(std::remainder(s.yaw,360.f));
        return {aerial?vec2(0):vec2(s.position.x,s.position.z),yaw,
            s.avatar?glm::radians(std::remainder(s.avatarYaw-s.yaw,360.f)):0.f,
            aerial?glm::clamp(975.f/zoom,370.f,1040.f):glm::clamp(r/zoom,48.f,970.f),aerial};
    }
    void wheel(float delta){zoom=glm::clamp(zoom*std::pow(1.25f,delta),.5f,2.5f);}
    bool contains(vec2 c,vec2 p,const State& s)const{
        return glm::distance(c,p)<=radius()+.5f || glm::distance(c+shortcut(),p)<=13.7f ||
               glm::distance(c+view(s).direction({0,-1})*(radius()-4.f),p)<=10.5f;
    }
    void drawBase(Canvas& ui,const View& v,vec2 c,bool hover,bool pressed,bool night)const{
        const vec2 uv=vec2(.5f)+v.focus/1700.f;
        ui.dialQuad(c,radius()+12.f,{v.angle,radius(),night?-3.25f:-3.f},
            {uv.x,uv.y,v.meters/1700.f,pressed?2.f:hover?1.f:0.f},ui.campusTexture());
    }
    static void marker(Canvas& ui,vec2 p,int type,unsigned color,bool hot){
        if(hot)ui.circle(p,12.4f,rgb(0xffcf70));
        ui.circle(p+vec2(0,1.5f),10.7f,rgb(0x1c2928,.37f));
        ui.circle(p,10.2f,rgb(0xfff9e3));
        ui.circle(p,8.75f,rgb(color));
        ui.icon(type,p,13.2f,rgb(0xffffff));
    }
    void drawNeedle(Canvas& ui,const View& v,vec2 c,bool hot,const std::string& nearby) const {
        if(!v.overview)ui.dialQuad(c,15.6f,{v.bearing,0,-4.f},{1,1,1,1});
        // 让 M 键徽章和表圈连在一起，北标经过时盖住连接处。
        const vec2 stud=c+shortcut()*.806f;
        ui.line(stud,c+shortcut(),6.3f,rgb(0x33212d));
        ui.line(stud,c+shortcut(),3.5f,rgb(0xefd5a8));
        const vec2 north=c+v.direction({0,-1})*(radius()-4.f);
        ui.circle(north+vec2(0,1),11.f,rgb(0x201622,.74f));
        ui.circle(north,10.6f,rgb(0xffe4a8));
        ui.circle(north,9.3f,rgb(0x98264a));
        ui.center("N",north,13,rgb(0xfff8e6),true);
        vec2 key=c+shortcut();
        ui.circle(key+vec2(0,1),14,rgb(0x201622,.44f));
        ui.circle(key,13.7f,rgb(0xfbf0d8));
        ui.circle(key,12.1f,rgb(hot?0xb3365c:0x762849));
        ui.center("M",key,14,rgb(0xfffbec),true);
        if(hot){
            const std::string title=nearby.empty()?u8"校园地图  ·  滚轮缩放":nearby;
            const float w=ui.measure(title,13,true)+44.f;
            const vec2 label(c.x+std::min(0.f,100.f-w*.5f),c.y+116.f);
            ui.box({label.x-w*.5f,label.y-14,w,28},rgb(0x231e2b,.92f),9);
            ui.icon(0,{label.x-w*.5f+17,label.y},16,rgb(0xffdc9f));
            ui.center(title,{label.x+10,label.y},13,rgb(0xfff8eb),true);
        }
    }
};
} // namespace nav
