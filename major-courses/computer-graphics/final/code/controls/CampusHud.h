#pragma once
namespace nav {
// 只维护界面自身的展开状态。时钟、相机、阴影等状态仍来自 State，键盘和点击显示一致。
struct Hud {
    enum Action { Clock=-40,Track=-41,Play=-42,Rate=-43,Fly=-44,Ground=-45,Student=-46,
                  Names=-47,Shadow=-48,Reset=-49,Clean=-50,Blank=-51 };
    bool expanded=false,hidden=false;
    float hideAge=0.f;
    static constexpr unsigned gold(){return 0xffda96;}
    static constexpr unsigned pale(){return 0xfff8e9;}
    static constexpr unsigned textInk(){return 0x302735;}
    Rect strip()const{return {22,22,375,52};}
    Rect clock()const{return {27,27,122,42};}
    Rect quick(int mode)const{
        const int col=mode==CampusClock::Dawn?0:mode+1;
        return {157.f+float(col)*58,29,54,38};
    }
    Rect popover()const{return {22,82,375,168};}
    Rect track()const{return {40,136,339,71};}
    Rect play()const{return {220,94,99,31};}
    Rect rate()const{return {325,94,56,31};}
    Rect modeBar(float h)const{return {22,h-72,271,50};}
    Rect tools(float w,float h)const{return {w-226,h-72,204,50};}
    Rect camera(int i,float h)const{return {28.f+i*87.f,h-66,85,38};}
    Rect tool(int i,float w,float h)const{return {w-220.f+49.f*i,h-66,45,38};}
    int hit(vec2 p,float w,float h,int lighting)const {
        if(strip().has(p)){
            if(clock().has(p))return Clock;
            for(int i=0;i<4;++i)if(quick(i).has(p))return lighting-i;
            return Blank;
        }
        if(expanded && popover().has(p)){
            if(play().has(p))return Play;
            if(rate().has(p))return Rate;
            if(track().pad(8).has(p))return Track;
            return Blank;
        }
        // 在同一条底栏内按最近按钮分区，圆角内缘和两枚图标间没有点击死区。
        if(modeBar(h).has(p))return Fly-glm::clamp(int((p.x-27.f)/87.f),0,2);
        if(tools(w,h).has(p))return Names-glm::clamp(int((p.x-w+222.f)/49.f),0,3);
        return 0;
    }
    void scrub(CampusClock& c,vec2 p)const{
        const auto r=track();
        const float u=glm::clamp((p.x-r.x)/r.w,0.f,1.f);
        c.set(std::min(1439.f,std::round(u*1440.f))/60.f);
        c.dragging=true;
    }
    void clockWheel(CampusClock& c,float dy)const{
        c.set(c.hour+dy/6.f);
    }
    void drawClock(Canvas& ui,const CampusClock& c,int hover,int pressed,int lighting)const {
        const Rect time=clock();
        ui.plate(strip(),15);
        const int period=CampusClock::period(c.hour);
        const int icon=period==CampusClock::Dawn?21:period==CampusClock::Day?22:period==CampusClock::Sunset?23:24;
        if(hover==Clock||expanded)ui.box(time,rgb(pale(),.088f),10);
        ui.icon(icon,{48,time.center().y},24,rgb(gold()));
        ui.center(c.text(),{95,time.center().y},19.5f,rgb(pale()),true);
        ui.icon(expanded?33:25,{135,time.center().y},14,rgb(hover==Clock?gold():0xd9caba));
        ui.box({151,36,1,24},rgb(0xffedd5,.24f));
        for(int i=0;i<4;++i){
            const Rect b=quick(i);
            bool selected=c.mode==i;
            const int id=lighting-i;
            if(selected)ui.box(b,rgb(pressed==id?0xedb86d:gold()),10);
            else if(hover==id)ui.box(b,rgb(pale(),pressed==id?.24f:.13f),10);
            ui.center(CampusClock::name(i),b.center(),14.5f,rgb(selected?textInk():hover==id?gold():pale()),true);
        }
        if(!expanded){
            if(hover==Clock)ui.hint({91,strip().y+strip().h},u8"调节时间");
            if(c.playing)ui.circle({31,32},3.4f,rgb(0x9fe6be));
            return;
        }
        ui.plate(popover(),15,.97f);
        ui.text(u8"昼夜循环",41,109,16.5f,rgb(pale()),true);
        Rect b=play();
        ui.box(b,rgb(c.playing?gold():pale(),c.playing?1.f:hover==Play?.21f:.11f),8);
        auto fg=rgb(c.playing?textInk():pale());
        ui.icon(c.playing?27:26,{b.x+19,109.5f},15,fg);
        ui.text(c.playing?u8"暂停":u8"自动流转",b.x+(c.playing?42:33),109.5f,13,fg,true);
        ui.box(rate(),rgb(pale(),hover==Rate?.20f:.09f),8);
        ui.center(std::to_string(c.speed)+u8"×",rate().center(),15,rgb(gold()),true);
        auto r=track();
        const float hour=c.hour/24.f;
        ui.panel(r,-7,{hour,0,0,1});
        const vec2 knob{r.x+hour*r.w,r.y+r.h};
        ui.box({r.x+3,r.y+r.h-1,r.w-6,2},rgb(0xffebca,.42f),1);
        ui.box({r.x+3,r.y+r.h-1,std::max(0.f,hour*r.w-3),2},rgb(gold()),1);
        ui.circle(knob,hover==Track||c.dragging?8:6.9f,rgb(0x231d28));
        ui.circle(knob,hover==Track||c.dragging?6.8f:5.6f,rgb(gold()));
        for(int j=0;j<5;++j){
            const char* values[]={"00:00","06:00","12:00","18:00","24:00"};
            float x=glm::clamp(r.x+r.w*j*.25f,r.x+16,r.x+r.w-16);
            ui.center(values[j],{x,228},11.7f,rgb(0xd6d4d5));
        }
        if(hover==Rate)ui.hint({popover().x+popover().w+57.f,rate().y-10.f},u8"时间流速");
    }
    void drawDock(Canvas& ui,const State& s,int hover,int pressed)const{
        const float w=ui.width,h=ui.height;
        const char* modes[]={u8"自由",u8"贴地",u8"人物"};
        const char* tips[]={u8"自由飞行   Q / E",u8"贴地步行   Shift + T",u8"人物漫游   Ctrl + T"};
        const int icons[]={28,29,30};
        const int current=s.avatar?2:s.groundFollow?1:0;
        ui.plate(modeBar(h),15);
        for(int j=0;j<3;++j){
            Rect b=camera(j,h);
            const bool hot=hover==Fly-j,active=current==j;
            if(active)ui.box(b,rgb(gold()),10);
            else if(hot)ui.box(b,rgb(pale(),pressed==hover?.23f:.14f),10);
            auto fg=rgb(active?textInk():hot?gold():pale());
            ui.icon(icons[j],{b.x+21,b.center().y},19,fg);
            ui.text(modes[j],b.x+37,b.center().y,14,fg,true);
            if(hot)ui.hint({b.center().x,h-72},tips[j],true);
        }
        ui.plate(tools(w,h),15);
        const int ids[]={20,32,31,38};
        const bool active[]={s.placeNames&&!s.hideForLake,s.shadows,false,false};
        const char* labels[]={u8"地名  Ctrl + N",u8"阴影  T",u8"复位  R",u8"净屏  Tab"};
        for(int j=0;j<4;++j){
            Rect b=tool(j,w,h);
            bool hot=hover==Names-j;
            if(hot || active[j])ui.box(b,rgb(active[j]?gold():pale(),pressed==Names-j?.31f:hot?.18f:.085f),9);
            ui.icon(ids[j],b.center(),20,rgb(active[j]?gold():hot||j>=2?pale():0xb1aeb4));
            if(hot)ui.hint({b.center().x,h-72},labels[j],true);
        }
    }
};
} // namespace nav
