#pragma once
#include "CampusMapDraw.h"
#include "CampusCompass.h"
#include "CampusHud.h"

// 导览数据只保存可选择的场景，不依赖运行目录中的批处理文件。
namespace nav {
struct Entry {
    std::string type,id,name,detail,query;
    int category,priority;
    vec2 anchor,printed;
};
inline std::vector<Entry> readScenes(){
    campus::Input file("assets/navigation/scenes.tsv");
    std::vector<Entry> result;
    std::set<std::string> seen;
    std::string row;
    while(std::getline(file,row)){
        if(row.empty())continue;
        std::istringstream in(row);
        Entry e;
        if(!(in>>e.type>>e.id>>e.category>>e.priority>>e.anchor.x>>e.anchor.y>>e.printed.x>>e.printed.y)
             || in.get()!='\t' || !std::getline(in,e.name,'\t') || !std::getline(in,e.detail,'\t')
             || !std::getline(in,e.query) || e.name.empty() || e.detail.empty() ||
             e.category<1 || e.category>6 || !seen.insert(e.type+e.id).second ||
             !std::isfinite(e.anchor.x) || !std::isfinite(e.anchor.y))
            throw std::runtime_error("Invalid map entry: "+row);
        result.push_back(e);
    }
    if(result.empty())throw std::runtime_error("Empty campus map");
    return result;
}
inline void visit(State& s,const Entry& e){
    // 结束跟随和拖拽，保留已操作的物体、阴影与标注设置。
    s.avatar=s.avatarPlaced=s.groundFollow=s.busFollow=s.swanFollow=s.dragging=false;
    s.motion=AvatarMotion{};
    s.gateSelection=-1;
    s.lakeLens=s.hideForLake=false;s.fov=52.f;
    s.speed=10;
    if(e.type=="view"){
        int id=std::stoi(e.id);
        if(id<1||id>LAST_CAMPUS_VIEW)throw std::runtime_error("Unknown camera: "+e.id);
        resetView(s,id);
        if(isEveningView(id))s.clock.preset(CampusClock::Night);
    }else if(e.type=="gate"){
        const auto& group=campusGateViews();
        auto it=std::find_if(group.begin(),group.end(),[&](const GateView& g){return g.id==e.id;});
        if(it==group.end())throw std::runtime_error("Unknown entrance: "+e.id);
        s.gateSelection=int(it-group.begin());
        aimCamera(s,it->eye,it->target);
    }else throw std::runtime_error("Invalid camera: "+e.id);
}

static const char* const categories[]={u8"精选",u8"教学",u8"生活",u8"文体",u8"景观",u8"校门",u8"校道"};
const int categoryCount=sizeof(categories)/sizeof(categories[0]);
static const unsigned colors[]={0x8d264e,0x574982,0xb5592f,0x236985,0x24755b,0x992946,0x25665e,0x614655};
const unsigned wine=0x90264c,ink=0x302935,muted=0x746c76,white=0xffffff,cream=0xfffdf9;
inline std::string normalized(const std::string& s){
    std::string result;
    for(unsigned char c:s){
        if(c>=128)result+=c;
        else if(std::isalnum(c))result+=char(std::tolower(c));
    }
    return result;
}

class Map {
public:
    enum Action { None=-1,Open=-2,Close=-3,Search=-4,Clear=-5,ZoomIn=-6,ZoomOut=-7,
        Fit=-8,Locate=-9,Panel=-10,Reference=-11,ScrollBar=-12,All=-13,Lighting=-14,Tab=-20 };
    struct Pin {int id;vec2 point;Rect rect;std::string label;};
    struct Control {int action;Rect rect;};
    State& state;
    State home;
    std::vector<Entry> entries=readScenes();
    Canvas ui;
    std::vector<int> results;
    std::vector<Pin> pins;
    std::vector<Control> controls;
    Compass compass;
    Hud hud;
    float unit=1,zoom=1,scroll=0,W=1280,H=800;
    const float side=360,step=68,listTop=288;
    vec2 pan{0,0},mouse{-500,-500},last{0,0},press{0,0};
    bool opened=false,reference=false,typing=false,drag=false,down=false,hasVisited=false;
    int current=-1,category=0,pressed=None,focus=-1,hover=None;
    std::string query;
    GLFWcursor* hand=nullptr;
    GLFWcursor* beam=nullptr;
    GLFWwindow* window=nullptr;
    int cursorKind=0;
    explicit Map(State& s):state(s),home(s){ui.galleryRows=float((entries.size()+6)/7);filter();}
    ~Map(){
        if(hand)glfwDestroyCursor(hand);
        if(beam)glfwDestroyCursor(beam);
    }
    void attach(GLFWwindow* w){
        window=w;
        hand=glfwCreateStandardCursor(GLFW_HAND_CURSOR);
        beam=glfwCreateStandardCursor(GLFW_IBEAM_CURSOR);
        int width,height;
        glfwGetWindowSize(w,&width,&height);
        resize(width,height);
        if(glfwGetWindowAttrib(w,GLFW_VISIBLE)){
            double x,y;glfwGetCursorPos(w,&x,&y);
            motion(x,y);
        }
    }
    void resize(int width,int height){
        if(width<=0||height<=0)return;
        const float previousUnit=unit;
        unit=glm::clamp(std::min(width/1210.f,height/780.f),.48f,2.f);
        mouse*=previousUnit/unit;
        press*=previousUnit/unit;
        W=ui.width=width/unit; H=ui.height=height/unit;
        clampPan();
        scroll=glm::clamp(scroll,0.f,maxScroll());
        layout();
    }
    vec2 dialCenter() const { return {W-Compass::margin()-Compass::radius(),Compass::margin()+Compass::radius()}; }
    bool overDial(vec2 p) const { return !opened && !hud.hidden && compass.contains(dialCenter(),p,state); }
    Rect lightButton(int mode)const{return hud.quick(mode);}
    Rect tabButton(int index)const{const float cell=(side-32)/categoryCount;return {16+index*cell,212,cell-2.f,33};}
    Rect searchField()const{return {18,157,side-36,43};}
    Rect list()const{return {0,listTop,side,H-listTop-47};}
    Rect mapArea()const{return {side,0,W-side,H};}
    float maxScroll()const{return std::max(0.f,step*results.size()-list().h);}
    Rect thumb()const{
        const Rect l=list();float size=std::max(30.f,l.h*l.h/std::max(l.h,step*results.size()));
        return {side-7,listTop+(l.h-size)*scroll/std::max(maxScroll(),1.f),3,size};
    }
    vec2 mapSize()const{
        float h=std::min(H-26,(W-side-24)*(reference?1720.f/1279.f:1.f));
        return vec2(h*(reference?1279.f/1720.f:1.f),h)*zoom;
    }
    vec2 center()const{return mapArea().center()+pan;}
    vec2 project(vec2 world)const{return center()+mapSize()*(world/1700.f);}
    void clampPan(){
        vec2 size=mapSize(),area(W-side,H);
        vec2 amount=glm::max((size-area)*.5f+area*.25f,vec2(0));
        if(zoom<=1.001f)pan=vec2(0);
        else pan=glm::clamp(pan,-amount,amount);
    }
    void magnify(float multiplier,vec2 anchor){
        float old=zoom;
        zoom=glm::clamp(zoom*multiplier,1.f,7.5f);
        pan+=(anchor-center())*(1.f-zoom/old);
        clampPan();
    }
    void filter(){
        results.clear();scroll=0;focus=-1;
        const std::string term=normalized(query);
        for(int i=0;i<int(entries.size());++i){
            const Entry& e=entries[i];
            if(!term.empty()){
                if(e.query.find(term)!=std::string::npos)results.push_back(i);
            }else if(category==0?e.priority<50:category==e.category){
                results.push_back(i);
            }
        }
        if(!term.empty()){
            std::stable_sort(results.begin(),results.end(),[&](int a,int b){
                auto score=[&](int i){const auto& e=entries[i];
                    return normalized(e.name)==term?0:e.query.find(term)==0?1:e.query.find("|"+term)!=std::string::npos?2:3;};
                return score(a)<score(b);
            });
        }
    }
    void closeTime(){
        hud.expanded=false;
        state.clock.dragging=false;
        if(pressed==Hud::Track)pressed=None;
        down=drag=false;
        updateHover();
    }
    void toggleClean(){
        closeTime();
        hud.hidden=!hud.hidden;
        hud.hideAge=0;
        updateHover();
    }
    void open(bool value){
        hud.hidden=false;
        closeTime();
        if(!value)hasVisited=true;
        opened=value;typing=drag=down=state.dragging=false;
        focus=-1;pressed=None;
        layout();
    }
    void jump(int id){
        visit(state,entries.at(id));
        current=id;
        home=state;
        open(false);
    }
    void reset(){
        const CampusClock keep=state.clock;
        state=home;
        state.clock=keep;
        state.clock.dragging=false;
        state.avatarPlaced=state.dragging=false;
        state.motion=AvatarMotion{};
    }
    void resetMap(){
        pan=vec2(0);zoom=1;
    }
    void setCategory(int id){
        query.clear();category=id;typing=false;filter();resetMap();
    }
    void action(int code){
        typing=false;
        if(code>=0){jump(code);return;}
        if(code==Hud::Clock)hud.expanded=!hud.expanded;
        else if(code==Hud::Play)state.clock.toggle();
        else if(code==Hud::Rate)state.clock.speed=state.clock.speed==4?1:2*state.clock.speed;
        else if(code<=Hud::Fly && code>=Hud::Student)setCameraMode(state,Hud::Fly-code);
        else if(code==Hud::Names)togglePlaceNames(state);
        else if(code==Hud::Shadow)state.shadows=!state.shadows;
        else if(code==Hud::Reset)reset();
        else if(code==Hud::Clean)toggleClean();
        else if(code<=Lighting && code>Lighting-4) {
            state.clock.preset(Lighting-code,true);
        }else if(code<=Tab && code>Tab-categoryCount)setCategory(Tab-code);
        else if(code==Open)open(true);
        else if(code==Close)open(false);
        else if(code==Search)typing=true;
        else if(code==Clear){query.clear();filter();typing=true;}
        else if(code==ZoomIn || code==ZoomOut)magnify(code==ZoomIn?1.38f:1.f/1.38f,mapArea().center());
        else if(code==Fit)resetMap();
        else if(code==Locate){
            reference=false;
            if(state.position.y>1000)resetMap();
            else{
                zoom=std::max(2.25f,zoom);
                pan=-mapSize()*(vec2(state.position.x,state.position.z)/1700.f);clampPan();
            }
        }else if(code==Reference){reference=!reference;resetMap();}
        else if(code==All)setCategory(0);
        layout();
    }

    int hit(vec2 p)const{
        if(!opened){
            if(hud.hidden)return None;
            int button=hud.hit(p,W,H,Lighting);
            if(button)return button;
            return overDial(p)?Open:None;
        }
        for(const auto& b:controls)if(b.rect.has(p))return b.action;
        if(list().has(p)){
            int row=int((p.y-listTop+scroll)/step);
            if(row>=0&&row<int(results.size()))return results[row];
        }
        if(p.x<side)return None;
        // 印刷图的文字有相邻区域，按最近锚点消除交叠热区的歧义。
        float best=1e6f;int selected=Panel;
        for(const auto& pin:pins){
            float gap=glm::distance(p,pin.point);
            if(!reference && pin.rect.has(p))return pin.id;
            if((pin.rect.has(p)||gap<6) && gap<best){best=gap;selected=pin.id;}
        }
        if(selected!=Panel)return selected;
        return Panel;
    }
    void updateHover(){
        hover=hit(mouse);
        const int kind=hover==Search?2:hover==None||hover==Panel||hover==Hud::Blank?0:1;
        if(kind!=cursorKind && window){
            glfwSetCursor(window,kind==1?hand:kind==2?beam:nullptr);
            cursorKind=kind;
        }
    }
    void motion(double x,double y){
        vec2 next(float(x)/unit,float(y)/unit);
        last=mouse;mouse=next;
        if(!opened && down && pressed==Hud::Track){
            hud.scrub(state.clock,mouse);
            hover=Hud::Track;
            return;
        }
        if(opened && down && (pressed==Panel || pressed>=0 || pressed==ScrollBar)){
            if(glm::distance(press,mouse)>4)drag=true;
            if(drag){
                if(pressed==ScrollBar) scroll=glm::clamp(scroll+(mouse.y-last.y)*maxScroll()/std::max(1.f,list().h-thumb().h),0.f,maxScroll());
                else if(press.x<side)scroll=glm::clamp(scroll+last.y-mouse.y,0.f,maxScroll());
                else {pan+=mouse-last;clampPan();}
                layout();return;
            }
        }
        updateHover();
    }
    bool click(bool start){
        if(start){
            if(!opened && hover==None){
                if(hud.expanded)closeTime();
                return false;
            }
            press=mouse;pressed=hit(mouse);drag=false;down=true;
            if(!opened && pressed==Hud::Track)hud.scrub(state.clock,mouse);
            return true;
        }
        if(!down)return opened;
        down=false;
        if(!opened && pressed==Hud::Track){
            hud.scrub(state.clock,mouse);
            state.clock.dragging=false;
            pressed=None;updateHover();return true;
        }
        if(!drag && pressed==hit(mouse))action(pressed);
        pressed=None;drag=false;return true;
    }
    void wheel(float y){
        if(!opened){
            if(overDial(mouse))compass.wheel(y);
            return;
        }
        if(mouse.x<side)scroll=glm::clamp(scroll-y*step*1.55f,0.f,maxScroll());
        else magnify(std::pow(1.23f,y),mouse);
        focus=-1;
        layout();
    }
    void character(unsigned cp){
        if(!opened || !typing || cp<32 || cp>65535 || query.size()>75)return;
        const auto s=utf8(cp);
        if(ui.measure(query+s,15)<searchField().w-77){
            query+=s;filter();resetMap();layout();
        }
    }
    void key(int key,int mods){
        if(key==GLFW_KEY_ESCAPE){open(false);return;}
        if(key==GLFW_KEY_M&&!typing){open(false);return;}
        if(key==GLFW_KEY_F && (mods&GLFW_MOD_CONTROL)){typing=true;return;}
        if(key==GLFW_KEY_BACKSPACE&&typing&&!query.empty()){
            do{unsigned c=(unsigned char)query.back();query.pop_back();if((c&192)!=128)break;}while(!query.empty());
            filter();layout();
        }else if(key==GLFW_KEY_ENTER||key==GLFW_KEY_KP_ENTER){
            if(!results.empty())jump(results[std::max(0,focus)]);
        }else if((key==GLFW_KEY_DOWN||key==GLFW_KEY_UP)&&!results.empty()){
            focus=glm::clamp(focus+(key==GLFW_KEY_DOWN?1:-1),0,int(results.size())-1);
            scroll=glm::clamp(scroll,std::max(0.f,(focus+1)*step-list().h),focus*step);
            layout();
        }
    }


    // 原图采用印刷版坐标。热点依照图上标注单独校准，避免把倾斜示意图误作等比例地图。
    void guidePins(){
        vec2 dim=mapSize(),start=center()-dim*.5f;
        for(int id:results){
            const auto& e=entries[id];
            vec2 q=e.printed;
            if(id==0)continue;
            vec2 p=start+q*dim/vec2(1279,1720);
            if(!mapArea().has(p))continue;
            const float half=glm::clamp(36*dim.x/1279,16.f,48.f);
            pins.push_back({id,p,{p.x-half-10,p.y-10,half*2+10,20},e.name});
        }
    }
    void layout(){
        pins.clear();controls.clear();
        if(!opened){updateHover();return;}
        controls.push_back({Close,{W-143,19,123,41}});
        if(campus::exists("assets/navigation/guide-2023.ppm"))controls.push_back({Reference,{side+21,20,131,40}});
        controls.push_back({ZoomIn,{W-64,H-214,43,42}});
        controls.push_back({ZoomOut,{W-64,H-172,43,42}});
        controls.push_back({Fit,{W-64,H-130,43,42}});
        controls.push_back({Locate,{W-64,H-78,43,43}});
        if(!query.empty())controls.push_back({Clear,{side-54,161,34,36}});
        controls.push_back({Search,searchField()});
        for(int i=0;i<categoryCount;++i)controls.push_back({Tab-i,tabButton(i)});
        if(maxScroll()>0)controls.push_back({ScrollBar,thumb().pad(5)});
        if(results.empty())controls.push_back({All,{side*.5f-58,listTop+179,116,36}});
        if(reference){guidePins();updateHover();return;}
        std::vector<Rect> used={{side+10,8,155,137},{W-155,8,148,68},
            {W-74,H-228,72,228},{side,H-79,352,79}};
        // 一个地点只在图上显示一个入口，子机位不参与排布。
        for(int id:results){
            if(id==0)continue;
            const auto& e=entries[id];
            vec2 p=project(e.anchor);
            if(!mapArea().pad(-7).has(p))continue;
            std::string title=e.name;
            float w=ui.measure(title,13.1f,true)+35,h=26;
            bool placed=false;
            for(float extra:{0.f,15.f,30.f}){
                if(placed)break;
                for(vec2 delta: {vec2(0,-22-extra),vec2(0,22+extra),vec2(w/2+10+extra,0),
                        vec2(-w/2-10-extra,0),vec2(w*.38f,-22-extra),vec2(-w*.38f,-22-extra),
                        vec2(w*.38f,22+extra),vec2(-w*.38f,22+extra)}){
                    Rect r(p.x+delta.x-w*.5f,p.y+delta.y-h*.5f,w,h);
                    if(r.x<side+10 || r.y<10 || r.x+r.w>W-10 || r.y+r.h>H-17)continue;
                    bool collision=false;
                    for(const auto& b:used)if(r.touches(b,4)||b.pad(2).has(p)){collision=true;break;}
                    // 给尚未排版的真实锚点留出空间，避免较早的名牌压住相邻校门。
                    if(!collision)for(int other:results) {
                        if(other!=0 && other!=id && r.pad(7).has(project(entries[other].anchor))){
                            collision=true;break;
                        }
                    }
                    if(collision)continue;
                    for(const auto& pin:pins)if(r.pad(4).has(pin.point)||glm::distance(pin.point,p)<11){collision=true;break;}
                    if(collision)continue;
                    pins.push_back({id,p,r,title});used.push_back(r);placed=true;break;
                }
            }
        }
        updateHover();
    }
    void drawSidebar(int lit,bool loading){
        for(int j=4;j>=1;--j)ui.box({side,0,j*4.f,H},rgb(0x302b26,.019f));
        ui.box({0,0,side,H},rgb(0xfffdf9));
        ui.photograph({0,0,side,140},2,0,true);
        ui.box({0,0,side,140},rgb(white),0,ui.heading);
        ui.box({0,139,side,1},rgb(0xf1cc92,.65f));
        Rect r=searchField();
        const bool over=hover==Search;
        ui.box(r,rgb(typing?wine:over?0xc5afb0:0xe7e1dc),12);
        ui.box(r.pad(typing?-1.6f:-1.f),rgb(typing?white:0xf8f6f3),11);
        ui.icon(7,{r.x+21,r.center().y},18,rgb(typing?wine:muted));
        if(query.empty()&&!typing){
            ui.text(u8"搜索地名或拼音",r.x+38,r.center().y,14,rgb(0x847b7b));
            ui.box({r.x+r.w-64,r.y+10,53,23},rgb(0xece7e3),6);
            ui.center("Ctrl+F",{r.x+r.w-37,r.center().y},11.7f,rgb(0x786e70),true);
        }else ui.text(query,r.x+38,r.center().y,15,rgb(ink));
        if(typing && int(glfwGetTime()*2)%2==0)ui.box({r.x+39+ui.measure(query,15),r.y+12,1.6f,19},rgb(wine));
        if(!query.empty()){
            ui.circle({side-37,r.center().y},10,rgb(hover==Clear?wine:0xece6e3));
            ui.icon(8,{side-37,r.center().y},14,rgb(hover==Clear?white:muted));
        }
        for(int i=0;i<categoryCount;++i){
            Rect b=tabButton(i);
            bool chosen=query.empty()&&category==i,hot=hover==Tab-i;
            if(chosen||hot)ui.box(b,rgb(chosen?wine:0xf4e6eb),10);
            ui.center(categories[i],b.center(),14,rgb(chosen?white:hot?wine:0x665e64),chosen);
        }
        ui.text(query.empty()?u8"地点导航":u8"搜索结果",21,269,14,rgb(ink),true);
        const std::string count=std::to_string(results.size())+u8" 个地点";
        ui.text(count,side-22-ui.measure(count,12.5f),269,12.5f,rgb(muted));
        ui.box({20,listTop-1,side-40,1},rgb(0xeee8e2));
        ui.setClip(list());
        for(int i=0;i<int(results.size());++i){
            float y=listTop+i*step-scroll;
            if(y+step<listTop || y>listTop+list().h)continue;
            int id=results[i];const Entry& e=entries[id];
            bool hot=lit==id,chosen=id==current;
            const float mid=y+step*.5f;
            if(hot||chosen){
                ui.box({11,y+3,side-24,step-6},rgb(pressed==id?0xf1dbe3:hot?0xf7e9ee:0xf4eee8),11);
                ui.box({11,mid-15,3,30},rgb(wine),1.5f);
            }
            ui.photograph({21,mid-23,74,46},id,8,false,hot?1.075f:1.f);
            ui.text(e.name,108,mid-10,15.8f,rgb(hot||chosen?wine:ink),true,side-166);
            ui.text(e.detail,108,mid+12,12.5f,rgb(muted),false,side-152);
            if(chosen){
                ui.box({side-91,mid-19,43,20},rgb(0xe9d7db),7);
                ui.center(u8"当前",{side-69.5f,mid-9},11.5f,rgb(wine),true);
            }
            if(hot)ui.circle({side-32,mid},12,rgb(wine));
            ui.icon(hot?14:9,{side-32,mid},hot?15:17,rgb(hot?white:0xb7aab0));
            if(!chosen&&!hot)ui.box({109,y+step-1,side-132,.9f},rgb(0xefeae6));
        }
        if(results.empty()){
            ui.circle({side*.5f,listTop+68},23,rgb(0xf4e7ea));
            ui.icon(7,{side*.5f,listTop+68},24,rgb(wine));
            ui.center(u8"没有找到地点",{side*.5f,listTop+123},17,rgb(ink),true);
            ui.center(u8"换个关键词试试",{side*.5f,listTop+150},14,rgb(muted));
            Rect b(side*.5f-58,listTop+179,116,36);
            ui.box(b,rgb(hover==All?0x712041:wine),10);
            ui.center(u8"返回地图",b.center(),13.5f,rgb(white),true);
        }
        if(maxScroll()>0)ui.box(thumb(),rgb(hover==ScrollBar||pressed==ScrollBar?wine:0xd6cdc9),1.5f);
        ui.unclip();
        ui.box({0,H-47,side,47},rgb(0xf6f2ed));
        ui.box({0,H-47,side,1},rgb(0xe5ded8));
        ui.icon(loading?37:20,{28,H-23},16,rgb(wine));
        ui.text(loading?u8"正在加载校园模型":u8"点击地点进入漫游",43,H-23,12.7f,rgb(0x6c6267));
        ui.icon(19,{side-84,H-23},15,rgb(wine));
        ui.text(state.clock.text(),side-69,H-23,13,rgb(wine),true);
    }
    void tool(Rect r,int what,int icon,const std::string& label,bool strong=false){
        const bool hot=hover==what;
        ui.shadow(r,13);
        const unsigned primary=pressed==what?0x651c36:hot?0xa8335d:wine;
        ui.box(r,rgb(strong?primary:0xe2d9d1),13);
        if(!strong)ui.box(r.pad(-1),rgb(hot?0xf8e9ed:cream),12);
        vec4 fg=rgb(strong?white:wine);
        ui.icon(icon,{r.x+23,r.center().y},18,fg);
        ui.text(label,r.x+40,r.center().y,14.3f,fg,true);
    }
    void drawControls(){
        if(campus::exists("assets/navigation/guide-2023.ppm"))tool({side+21,20,131,40},Reference,reference?0:39,reference?u8"互动地图":u8"2023 原图");
        tool({W-143,19,123,41},Close,hasVisited?35:18,hasVisited?u8"返回漫游":u8"进入漫游",true);
        const int ids[]={ZoomIn,ZoomOut,Fit,Locate};
        const char* titles[]={u8"放大",u8"缩小",u8"回到全图",u8"当前位置"};
        Rect back(W-64,H-214,43,126);
        ui.shadow(back,14);ui.box(back,rgb(cream),14);
        for(int j=0;j<4;++j){
            Rect b(W-64,j==3?H-78:H-214+j*42,43,42);
            const bool hot=hover==ids[j];
            if(j==3){
                ui.shadow(b,14);
                ui.box(b,rgb(hot?0xac375c:0x8b2548),14);
            }else if(hot)ui.box(b.pad(-3),rgb(pressed==ids[j]?0xefd5db:0xf8ecee),10);
            if(j==1||j==2)ui.box({b.x+9,b.y,b.w-18,1},rgb(0xe2d9d7));
            ui.icon(j+10,b.center(),21,rgb(j==3?white:hot?wine:ink));
            if(hot){
                float w=ui.measure(titles[j],13)+24;
                ui.box({b.x-w-9,b.y+6,w,30},rgb(ink),8);
                ui.center(titles[j],{b.x-w*.5f-9,b.y+21},13,rgb(white));
            }
        }
        if(!reference){
            vec2 north={side+46,113};
            ui.circle(north+vec2(.5f,2),25,rgb(ink,.08f));
            ui.circle(north,25,rgb(0xfffdf8));
            ui.circle(north,22,rgb(0xe8decf));
            ui.circle(north,21,rgb(0xfffdf8));
            ui.panel({north.x-19,north.y-19,38,38},-8,{1,1,1,1});
            ui.center("N",north+vec2(0,-32),12.5f,rgb(wine),true);
            float meters=zoom>4?25:zoom>2?50:100;
            float bar=meters*mapSize().x/1700.f;
            float left=side+23,y=H-47;
            ui.text(std::to_string(int(meters))+" m",left,y-12,11.5f,rgb(ink),true);
            ui.box({left,y,bar,2},rgb(ink));
            for(int j=0;j<3;++j)ui.box({left+bar*j*.5f,y-4,1.5f,6},rgb(ink));
            ui.text(u8"© OpenStreetMap contributors",left,H-17,11.5f,rgb(0x67685e));
        }
    }
    // 首次载入期间校园地图仍可拖动和选择。指示点只说明正在读入资源，
    // 不把文件数伪装为完成百分比。
    void loadingMark(vec2 center){
        Rect r(center.x-110,center.y-20,220,40);
        ui.shadow(r,12);ui.box(r,rgb(0x352737,.96f),12);
        ui.center(u8"正在加载校园模型",center+vec2(16,0),14,rgb(white),true);
        for(int i=0;i<3;++i){
            float phase=float(glfwGetTime()*5.)-i*1.24f;
            ui.circle(center+vec2(-83.f+9*i,-2.f*std::sin(phase)),2.7f,rgb(0xffe2a4,.75f+.25f*std::sin(phase)));
        }
    }
    // 只在刚进入步行模式时展示五秒，移动、加速和腾空分别点亮对应键帽。
    void drawCompass(){
        const auto view=compass.view(state);
        const vec2 c=dialCenter();
        const bool hot=hover==Open && !state.dragging;
        compass.drawBase(ui,view,c,hot,pressed==Open,state.clock.hour<6.f || state.clock.hour>=19.5f);
        // 附近图标用真实楼栋或道路锚点定位，不用观察相机的坐标。
        // 先放主要地标，并避开人物箭头、外圈与已有图标。
        std::array<vec2,5> occupied;
        std::string nearby;
        int n=0;
        for(const auto& e:entries){
            if(e.id=="1" || (view.overview && e.priority>=50)) continue;
            vec2 p=view.project(e.anchor);
            const float d=glm::length(p);
            if(d<25.f || d>Compass::fieldRadius()-11.f) continue;
            bool free=true;
            for(int k=0;k<n;++k) if(glm::distance(p,occupied[k])<23.f) free=false;
            if(!free) continue;
            occupied[n++]=p;
            const bool focusMarker=hot && glm::distance(mouse,c+p)<=10.4f;
            if(focusMarker){
                nearby=e.name;
                if(!view.overview)nearby+=u8"  ·  "+std::to_string(int(std::round(glm::distance(view.focus,e.anchor))))+u8" 米";
            }
            compass.marker(ui,c+p,e.category,colors[e.category],focusMarker);
            if(n==int(occupied.size()))break;
        }
        compass.drawNeedle(ui,view,c,hot,nearby);
    }
    void motionHelp(){
        const auto& m=state.motion;
        const float alpha=1.f-glm::smoothstep(4.5f,5.3f,m.hintAge);
        if ((!state.avatar && !state.groundFollow) || alpha<=0.f) return;
        const float x=W*.5f-166.f,y=H-65.f;
        ui.box({x-2,y-2,336,47},rgb(0xffe6b2,.36f*alpha),14);
        ui.box({x-1,y-1,334,45},rgb(0x24222d,.93f*alpha),13);
        auto key=[&](float left,float width,const char* label,const char* hint,bool active) {
            ui.box({x+left,y+9,width,25},rgb(active?0xffdb93:0xf4f2ed,alpha),5);
            ui.center(label,{x+left+width*.5f,y+21.5f},12.5f,rgb(0x282430,alpha),true);
            ui.text(hint,x+left+width+8,y+21.5f,14,rgb(white,alpha));
        };
        key(13,61,"WASD",u8"移动",state.walkBlend>.5f);
        key(127,47,"Shift",u8"跑步",m.runBlend>.1f);
        key(228,43,u8"空格",u8"跳跃",m.airborne);
    }
    void draw(int w,int h,bool loading=false){
        if(!opened && !loading && hud.hidden && hud.hideAge>=1.8f)return;
        ui.start(w,h,opened,reference);
        if(!opened && !loading && hud.hidden){
            const float alpha=1.f-glm::smoothstep(1.2f,1.8f,hud.hideAge);
            ui.box({W*.5f-121,H-74,242,40},rgb(0x24222d,.85f*alpha),12);
            ui.center(u8"按 Tab 或 Esc 恢复界面",{W*.5f,H-54},14,rgb(0xfff5da,alpha),true);
            ui.finish();return;
        }
        if(loading && !opened){
            ui.box({0,0,W,H},rgb(0xf5f4ec),-2);
            ui.shadow({W*.5f-170,H*.5f-186,340,178},17);
            ui.photograph({W*.5f-170,H*.5f-186,340,178},current>=0?current:2,17);
            ui.center(current>=0?entries[current].name:u8"深圳大学 · 粤海校区",{W*.5f,H*.5f+32},24,rgb(ink),true);
            loadingMark({W*.5f,H*.5f+99});
            ui.center(u8"M  返回地图",{W*.5f,H*.5f+154},13,rgb(muted),false);
            ui.finish();return;
        }
        if(!opened){
            hud.drawClock(ui,state.clock,hover,pressed,Lighting);
            hud.drawDock(ui,state,hover,pressed);
            drawCompass();
            motionHelp();
            ui.finish();return;
        }
        int lit=hover>=0?hover:focus>=0&&focus<int(results.size())?results[focus]:-1;
        ui.setClip(mapArea());
        ui.box(mapArea(),rgb(reference?0xf0eae2:0xf5f4ec),-2);
        vec2 dim=mapSize(),c=center();
        ui.box({c.x-dim.x*.5f,c.y-dim.y*.5f,dim.x,dim.y},rgb(white),0,reference?ui.guide:ui.base);
        for(const auto& p:pins){
            if(reference){
                const vec2 q(p.rect.x+4,p.point.y);
                ui.circle(q,lit==p.id?7.f:5.f,rgb(white));
                ui.circle(q,lit==p.id?5.f:3.5f,rgb(colors[entries[p.id].category]));continue;
            }
            const bool hot=p.id==lit;
            vec4 bg=rgb(hot?0x342135:colors[entries[p.id].category]);
            ui.line(p.point,p.rect.center(),3.3f,rgb(white));
            ui.line(p.point,p.rect.center(),1.8f,bg);
            ui.circle(p.point,hot?7:5.4f,rgb(white));
            ui.circle(p.point,hot?5:3.8f,bg);
        }
        if(!reference)for(const auto& p:pins){
            const auto& e=entries[p.id];
            const bool hot=p.id==lit, selected=p.id==current;
            const auto accent=colors[e.category];
            Rect r=p.rect;
            const float y=r.center().y;
            const vec2 badge(r.x+13,y);
            ui.shadow(r,13);
            ui.box(r.pad(1.1f),rgb(hot?0xfbd490:selected?wine:0x5d523f,hot||selected?.99f:.24f),14);
            ui.box(r,rgb(hot?0x862044:selected?0x38293b:0xfffcf5,.99f),13);
            ui.circle(badge,9.2f,rgb(hot||selected?0xffdda6:accent));
            ui.icon(e.category,badge,13.4f,rgb(hot||selected?0x492435:white));
            ui.text(p.label,r.x+26,y,13.1f,rgb(hot||selected?white:0x29262b),true);
        }
        if(!reference && state.position.y<1000){
            vec2 p=project({state.position.x,state.position.z});
            ui.circle(p,15,rgb(0x0774ee,.17f));ui.circle(p,9,rgb(white));ui.circle(p,6,rgb(0x0878eb));
            float a=glm::radians(state.yaw);
            ui.line(p,p+vec2(std::cos(a),std::sin(a))*14.f,3,rgb(0x0878eb));
        }
        if(lit>=0){
            const auto& e=entries[lit];
            vec2 p=project(e.anchor);
            bool found=false;
            for(const auto& b:pins)if(b.id==lit){found=true;p=b.point;break;}
            if(lit!=0 && (!reference || found)){
                if(!found && mapArea().has(p)){
                    ui.circle(p,17,rgb(wine,.23f));ui.circle(p,10,rgb(white));ui.circle(p,7,rgb(wine));
                }
                const std::string title=e.name+u8" · "+e.detail;
                float length=ui.measure(title,14,true)+32;
                // 补充说明固定在下方，不覆盖其他地点按钮。
                float x=side+std::max(216.f,(W-side-length)*.5f);
                float y=H-53;
                if(mapArea().has(p)){
                    ui.box({x,y,length,34},rgb(0x2e2536,.95f),8);
                    ui.center(title,{x+length*.5f,y+17},14,rgb(white),true);
                }
            }
        }
        ui.unclip();
        drawControls();drawSidebar(lit,loading);
        if(loading && lit<0){
            float u=.5f+.5f*std::sin(float(glfwGetTime())*3.f);
            ui.box({20+u*(side-126),H-48,86,2},rgb(wine),1);
        }
        ui.finish();
    }
};
} // namespace nav

namespace nav {
// 无需显卡的输入回归。每个按钮都走命中、按下、释放和场景切换的完整逻辑。
inline int checkMap(){
    State s;resetView(s,1);
    Map m(s);
    const auto require=[](bool ok,const char* message){if(!ok)throw std::runtime_error(message);};
    auto point=[&](vec2 p){m.motion(p.x*m.unit,p.y*m.unit);};
    auto click=[&](vec2 p){point(p);m.click(true);m.click(false);};
    int checks=0;
    for(vec2 size:{vec2(1280,800),vec2(800,520),vec2(1024,768),vec2(1920,1080),vec2(2560,1440)}){
        m.resize(int(size.x),int(size.y));
        // 轮盘与全图的缩放状态分离。四角不响应点击，以免挤占转头区域。
        m.open(false);
        const vec2 c=m.dialCenter();
        require(m.hit(c)==Map::Open && m.hit(c+vec2(-85,85))==Map::None &&
                m.hit(c+Compass::shortcut())==Map::Open,"Circular map input bounds");
        point(c);m.wheel(1);
        require(m.compass.zoom>1.f && m.zoom==1.f,"Compass wheel was not isolated");
        m.wheel(-1);
        require(std::abs(m.compass.zoom-1.f)<.0001f,"Compass zoom reset failed");
        point(c);m.click(true);point(c-vec2(175,0));m.click(false);
        require(!m.opened,"Drag out of compass opened the map");
        State test;test.position={140,2,20};test.avatar=true;
        for(int a=-360;a<360;a+=15){
            test.yaw=float(a);test.avatarYaw=test.yaw+90.f;
            const auto v=m.compass.view(test);
            vec2 ahead(std::cos(v.angle),std::sin(v.angle));
            vec2 side(-ahead.y,ahead.x);
            require(glm::length(v.project(v.focus))<.001f &&
                    glm::length(v.project(v.focus+ahead*v.meters)-vec2(0,-80))<.002f &&
                    glm::length(v.project(v.focus+side*v.meters)-vec2(80,0))<.002f &&
                    std::abs(v.bearing-PI*.5f)<.0001f,"Incorrect rotating map bearing");
        }
        click(c+Compass::shortcut());
        require(m.opened,"Shortcut badge failed");
        m.setCategory(0);m.layout();

        for(int tab=0;tab<categoryCount;++tab){
            click(m.tabButton(tab).center());
            require(m.category==tab && !m.results.empty(),"Map tab failed");
            if(m.pins.size()+(tab==0||tab==4?1u:0u)!=m.results.size()){
                std::cerr<<"Unplaced map pins at "<<size.x<<"x"<<size.y<<" in "<<categories[tab]<<"\n";
                for(int i:m.results)if(i!=0&&std::none_of(m.pins.begin(),m.pins.end(),[&](const Map::Pin& p){return p.id==i;}))std::cerr<<m.entries[i].name<<"\n";
                throw std::runtime_error("Map pin is missing");
            }
            m.action(Map::Reference);
            for(const auto& printed:m.pins)require(m.hit(printed.point)==printed.id,"Incorrect guide hotspot");
            m.action(Map::Reference);
            const auto pins=m.pins;
            for(const auto& pin:pins){
                require(m.hit(pin.rect.center())==pin.id,"Unclickable map label");
                for(const auto& other:pins)if(other.id!=pin.id)
                    require(!other.rect.touches(pin.rect),"Map labels overlap");
                click(pin.rect.center());
                require(!m.opened&&m.current==pin.id,"Wrong map destination");
                click(m.dialCenter());require(m.opened,"Map cannot reopen");
                ++checks;
            }
        }
        for(int i=0;i<int(m.entries.size());++i){
            const auto& e=m.entries[i];
            m.setCategory(e.category);m.layout();
            auto it=std::find(m.results.begin(),m.results.end(),i);
            require(it!=m.results.end(),"Missing scene in map directory");
            int row=int(it-m.results.begin());
            m.scroll=std::min(m.maxScroll(),row*m.step);m.layout();
            click({95,m.listTop+row*m.step+24-m.scroll});
            require(!m.opened&&m.current==i&&std::isfinite(s.pitch)&&std::isfinite(s.yaw),"Invalid directory jump");
            if(e.type=="view"){
                State expected;resetView(expected,std::stoi(e.id));
                require(expected.position==s.position&&expected.pitch==s.pitch&&expected.yaw==s.yaw,"View mismatch");
            }else require(s.gateSelection>=0&&campusGateViews()[s.gateSelection].id==e.id,"Gate mismatch");
            m.open(true);++checks;
        }
        m.setCategory(0);m.layout();
        vec2 start=m.pins.front().rect.center();point(start);
        m.wheel(3);vec2 before=m.pan;
        m.click(true);point(start+vec2(57,38));m.click(false);
        require(m.opened&&glm::length(m.pan-before)>5,"Map drag triggered a jump");
        m.action(Map::Fit);
        require(m.zoom==1&&m.pan==vec2(0),"Map zoom reset failed");
        for(std::string text:{std::string(u8"文山湖"),std::string("wsh"),std::string("wenshanhu")}){
            m.action(Map::Clear);
            for(size_t n=0;n<text.size();)m.character(nextChar(text,n));
            require(!m.results.empty()&&m.entries[m.results[0]].name==u8"文山湖","Map search failed");
        }
        m.key(GLFW_KEY_ENTER,0);
        require(!m.opened&&m.entries[m.current].name==u8"文山湖","Search did not jump");
        m.open(true);m.setCategory(0);m.action(Map::Reference);
        require(!m.pins.empty(),"Missing printed guide buttons");
        click(m.pins.front().point);require(!m.opened,"Guide click failed");
        m.open(true);m.action(Map::Reference);
        State previous=s;
        m.key(GLFW_KEY_ESCAPE,0);
        for(int mode:{3,1,2,0}){
            click(m.lightButton(mode).center());
            require(!m.opened && s.clock.mode==mode && s.position==previous.position,"Lighting moved the camera");
        }
        require(!m.opened&&s.position==previous.position,"Closing map moved camera");
        s.clock.tick(2.f);
        click(m.hud.clock().center());
        require(m.hud.expanded,"Clock panel did not open");
        const Rect bar=m.hud.track();
        point(bar.center());m.click(true);
        point({bar.x+bar.w*.75f,bar.y+5});m.click(false);
        require(s.clock.text()=="18:00"&&!s.clock.dragging&&s.yaw==previous.yaw,"Time drag changed the camera");
        click(m.hud.rate().center());click(m.hud.play().center());
        s.clock.tick(2.5f);
        require(s.clock.playing&&s.clock.speed==2&&std::abs(s.clock.hour-19.f)<.001f,"Time playback rate");
        click(m.hud.play().center());
        const float paused=s.clock.hour;
        s.clock.tick(30.f);
        require(!s.clock.playing&&paused==s.clock.hour,"Pause failed");
        click(m.hud.clock().center());
        click(m.hud.camera(2,m.H).center());require(s.avatar&&!s.groundFollow,"Avatar button failed");
        click(m.hud.camera(1,m.H).center());require(!s.avatar&&s.groundFollow,"Walking button failed");
        click(m.hud.camera(0,m.H).center());require(!s.avatar&&!s.groundFollow,"Fly button failed");
        const bool beforeShadows=s.shadows;
        click(m.hud.tool(1,m.W,m.H).center());require(beforeShadows!=s.shadows,"Shadow button failed");
        click(m.hud.tool(3,m.W,m.H).center());require(m.hud.hidden&&m.hit(m.dialCenter())==Map::None,"Hidden map is clickable");
        m.toggleClean();
        click(m.hud.tool(2,m.W,m.H).center());require(s.clock.hour==paused,"Reset changed time");
        s.clock=CampusClock{};
    }
    std::cout<<"Map check passed: "<<m.entries.size()<<" destinations, "<<checks<<" clicks over 5 window sizes.\n";
    return 0;
}
} // namespace nav
