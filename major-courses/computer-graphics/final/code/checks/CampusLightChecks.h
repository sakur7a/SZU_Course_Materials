#pragma once
// 评分项回归。命令行检查可独立于窗口运行，输出的单位均为场景米。
int checkCampusLight(){
    auto require=[](bool ok,const char* text){if(!ok)throw std::runtime_error(text);};
    for(auto name:campusLight::materialNames){
        const auto bytes=campusLight::mapData(name);
        unsigned c0=255,c1=0,h0=255,h1=0;
        for(size_t i=0;i<bytes.size();i+=4){
            c0=std::min(c0,unsigned(bytes[i]));c1=std::max(c1,unsigned(bytes[i]));
            h0=std::min(h0,unsigned(bytes[i+3]));h1=std::max(h1,unsigned(bytes[i+3]));
        }
        require(c1>c0+12 && h1>h0+10,"Missing color or relief variation");
    }
    const glm::mat4 plaza=glm::translate(glm::mat4(1),glm::vec3(-108,18,36));
    const tianren::Frames first(plaza,0),second(plaza,90);
    const glm::vec3 base(first.pedestal[3]);
    require(glm::distance(base,glm::vec3(second.pedestal[3]))<.0001f,"Pedestal rotates with hub");
    const glm::vec3 center(first.meridian[3]);
    require(glm::distance(center,glm::vec3(second.tilted[3]))<.0001f,"Ring hierarchy drifted");
    const glm::vec3 start=glm::vec3(first.axle[3])-center,end=glm::vec3(second.axle[3])-center;
    require(std::abs(glm::length(start)-1.267f)<.0001f &&
        std::abs(glm::dot(start,end))<.0001f && std::abs(glm::length(start)-glm::length(end))<.0001f,
        "Axle did not inherit the turntable transform");
    const auto jets=tianren::streams();
    require(jets.size()==tianren::jets*48*7*6,"Incomplete water jets");
    float yMax=0.f;
    for(const Vertex& v:jets){
        require(std::isfinite(v.p.y) && glm::length(v.n)>.99f,"Invalid stream geometry");
        yMax=std::max(yMax,v.p.y);
        if(v.uv.x>.9999f)require(std::abs(v.p.y-tianren::waterY)<.02f,"Stream misses the pool");
    }
    require(yMax>1.80f&&yMax<1.90f,"Jet height changed");
    campusLight::Lamps lamps;
    require(lamps.sources.size()>180,"Missing campus lights");
    // 按灯的作用半径复核所有相交网格，不局限于灯具所在的一格。
    const int side=campusLight::Lamps::cells;
    const float pitch=campusLight::Lamps::cell;
    size_t cursor=side*side;
    int maxLights=0;
    for(int j=0;j<side;++j)for(int i=0;i<side;++i){
        const auto bucket=lamps.table[j*side+i];
        require(int(bucket.x)==int(cursor) && bucket.y>=0 && cursor+size_t(bucket.y)<=lamps.table.size(),
                "Invalid packed light range");
        size_t count=0;
        for(const auto& p:lamps.sources){
            const float dx=std::max(0.f,std::abs((i+.5f-side/2)*pitch-p.x)-.5f*pitch);
            const float dz=std::max(0.f,std::abs((j+.5f-side/2)*pitch-p.z)-.5f*pitch);
            if(dx*dx+dz*dz>=p.w*p.w)continue;
            require(count<size_t(bucket.y) && lamps.table[cursor+count]==p,"Missing light coverage");
            ++count;
        }
        require(count==size_t(bucket.y),"Unexpected light in spatial index");
        maxLights=std::max(maxLights,int(count));
        cursor+=count;
    }
    for(int i=0;i<4;++i){
        const campusLight::Sun sun(i);
        require(sun.direction.y>.1f && std::abs(glm::length(sun.direction)-1)<.001f,"Invalid primary light");
    }
    // 每分钟抽样一遍完整昼夜，检查日出、日落、跨午夜与平滑过渡。
    CampusClock clock;
    campusLight::Sun last(0.f);
    for(int minute=1;minute<=1440;++minute){
        clock.set(minute/60.f);
        const campusLight::Sun cur(clock.hour);
        require(cur.direction.y>.09f && std::abs(glm::length(cur.direction)-1)<.0001f &&
                cur.lamps>=0.f && cur.lamps<=1.f && cur.warm+cur.night<=1.0001f &&
                glm::length(cur.direction-last.direction)<.055f &&
                glm::length(cur.horizon-last.horizon)<.045f,"Discontinuous daylight");
        last=cur;
    }
    clock.preset(CampusClock::Night);
    clock.preset(CampusClock::Dawn,true);
    clock.tick(.40f);
    require(clock.moving()&&(clock.hour>21.f||clock.hour<6.5f),"Midnight transition");
    clock.tick(1.f);
    require(!clock.moving()&&clock.text()=="06:30","Dawn transition");
    clock.set(CampusClock::parse("23:59"));clock.toggle();clock.tick(1.f);
    require(clock.playing && clock.text()=="00:11","Clock rollover");
    std::cout<<"Lighting check passed: "<<campusLight::materialCount<<" RGB-height textures, "
             <<lamps.sources.size()<<" local lights, "<<campusLight::siteLamps().size()
             <<" plaza and road fixtures, "<<streets::sites().lights.size()
             <<" street light sources, up to "<<maxLights<<" per cell, 4 light settings, 1440 clock checks, 8 water jets, 90 degree hierarchy rotation.\n";
    return 0;
}

// 固定仿真时刻，便于对照光照和阴影的单一变量。一次加载场景后采集多机位原始帧。
void reviewCampusLight(Renderer& r,GLFWwindow* window,const std::string& prefix){
    int width,height;glfwGetFramebufferSize(window,&width,&height);
    if(width<=0 || height<=0)throw std::runtime_error("No graphics surface for review");
    struct Shot {const char* name;int view;};
    const Shot shots[]={{"fountain",FOUNTAIN_VIEW},{"square",2},{"library",25},{"south-library",35},
        {"lake",33},{"road",NORTH_ROAD_VIEW},{"tower",5},{"terrace",WENSHAN_GARDEN_VIEW},{"aerial",1}};
    int index=0;
    auto capture=[&](const std::string& file,State scene,float t,bool cache=true){
        // 第一帧用于刷新跨机位遮挡查询。第二帧才读取，由同一套实际渲染器生成。
        for(int j=0;j<2;++j){
            render(r,scene,width,height,t,cache);
            glFinish();
            GLenum error=glGetError();
            if(error!=GL_NO_ERROR)throw std::runtime_error("OpenGL error "+std::to_string(error)+" for "+file);
        }
        saveScreenshot(prefix+file+".ppm",width,height);
        std::cout<<file<<" "<<width<<"x"<<height<<"\n"<<std::flush;
        ++index;
    };
    for(int mode=0;mode<3;++mode){
        for(const auto& shot:shots){
            State s;resetView(s,shot.view);s.placeNames=false;
            s.clock.preset(mode);
            std::string key=std::string(shot.name)+(mode==0?"-day":mode==1?"-sunset":"-night");
            capture(key,s,1.25f);
            if(shot.view==FOUNTAIN_VIEW){
                if(mode==0){
                    capture("fountain-no-cache",s,1.25f,false);
                    capture("fountain-flow",s,1.54f);
                    State bare=s;bare.finishTextures=false;
                    capture("fountain-no-textures",bare,1.25f);
                    State changed=s;changed.armillaryAngle=47;
                    capture("fountain-turn",changed,1.25f);
                    changed=s;changed.contactShading=false;capture("fountain-no-contact",changed,1.25f);
                    changed=s;changed.shadows=false;capture("fountain-unshaded",changed,1.25f);
                }
                State front=s;aimCamera(front,{-108.f,20.15f,24.5f},{-108.f,20.6f,36.f});
                capture("front-"+std::to_string(mode),front,1.25f);
                State raised=s;aimCamera(raised,{-114.5f,26.4f,29.5f},{-108,18.8f,36});
                capture("detail-"+std::to_string(mode),raised,1.25f);
                if(mode==0){
                    State comparison=raised;comparison.shadows=false;
                    capture("detail-unshaded",comparison,1.25f);
                    comparison=raised;comparison.armillaryAngle=47;
                    capture("detail-turned",comparison,1.25f);
                    raised.finishTextures=false;capture("detail-solid",raised,1.25f);
                    State close=s;aimCamera(close,{-105.92f,20.31f,32.07f},{-108.f,20.69f,36.f});
                    capture("material-close",close,1.25f);
                    close.finishTextures=false;capture("material-solid",close,1.25f);
                    State bronze=s;aimCamera(bronze,{-106.9f,21.54f,33.78f},{-107.15f,22.15f,36.f});
                    capture("bronze-probe",bronze,1.25f);
                    bronze.metalProbe=false;capture("bronze-sky",bronze,1.25f);
                }
            }
            if(mode==1 && (shot.view==25||shot.view==2||shot.view==NORTH_ROAD_VIEW)){
                s.shadows=false;capture(key+"-unshaded",s,1.25f);
            }
        }
    }
    // 同一盏路灯下，固定主光、姿态与接触阴影，只切换局部光的遮挡。
    State walk;walk.clock.preset(2);walk.avatar=true;walk.placeNames=false;
    aimCamera(walk,{296.05f,21.7f,-636.9f},{297.f,21.7f,-646.f});
    moveAvatar(walk,r.heights,r.walking,0,false,false,false,false);
    State empty=walk;empty.avatar=false;
    empty.position-=cameraDirection(walk)*walk.avatarDistance+glm::vec3(0,.82f,0);
    capture("lantern-empty",empty,1.25f);
    capture("lantern-shadow",walk,1.25f);
    State unlit=walk;unlit.lampShadows=false;capture("lantern-direct",unlit,1.25f);
    for(int i=0;i<30;++i)moveAvatar(walk,r.heights,r.walking,1.f/45.f,true,false,false,false);
    capture("lantern-walk",walk,1.25f);
    capture("lantern-cleared",empty,1.25f);
    std::cout<<"Rendered "<<index<<" review frames.\n";
}
