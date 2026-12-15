#pragma once
// 固定天人广场机位，按实际控件走完选时、拖动、改变倍速、播放和暂停。
void reviewTimeline(Renderer& renderer,GLFWwindow* window,const std::string& folder,const std::string& movie){
    int width=0,height=0;
    glfwGetFramebufferSize(window,&width,&height);
    if(width!=1280||height!=800)throw std::runtime_error("Expected 1280 x 800 clock review");
    auto& map=navigation(window);
    auto& s=map.state;
    resetView(s,FOUNTAIN_VIEW);
    s.clock.preset(CampusClock::Dawn);
    s.placeNames=false;map.open(false);map.hud.expanded=false;
    auto point=[&](glm::vec2 xy){map.motion(xy.x*map.unit,xy.y*map.unit);};
    auto click=[&](nav::Rect rect){point(rect.center());map.click(true);map.click(false);};
    point({0,0});
    CampusFilm film(movie,width,height);
    std::ofstream track;
    if(!folder.empty()){
        track.open(folder+"clock.csv");
        if(!track)throw std::runtime_error("Cannot write clock review");
        track<<"frame,hour,preset,playing,speed,expanded,lamps,night\n";
    }
    const std::map<int,std::string> samples={{0,"dawn"},{37,"open"},{64,"morning"},{90,"day"},
        {123,"afternoon"},{147,"sunset"},{174,"twilight"},{199,"night"},{226,"scrub"},
        {259,"noon"},{277,"sunrise"},{306,"playing"},{328,"paused"},{355,"closed"}};
    for(int i=0;i<360;++i){
        if(i==18)click(map.hud.clock());
        if(i==25)point({0,0});
        if(i==48)click(map.lightButton(CampusClock::Day));
        if(i==102)click(map.lightButton(CampusClock::Sunset));
        if(i==158)click(map.lightButton(CampusClock::Night));
        if(i>=217&&i<=282){
            const auto bar=map.hud.track();
            const float hour=glm::mix(21.f,5.65f,glm::smoothstep(217.f,282.f,float(i)));
            point({bar.x+bar.w*hour/24.f,bar.center().y});
            if(i==217)map.click(true);
            if(i==282)map.click(false);
        }
        if(i==284||i==288)click(map.hud.rate());
        if(i==292||i==326)click(map.hud.play());
        if(i==298||i==329)point({0,0});
        if(i==339){click(map.hud.clock());point({0,0});}
        s.clock.tick(1.f/30.f);
        if(track.is_open()){
            const campusLight::Sun light(s.clock.hour);
            track<<i<<','<<s.clock.hour<<','<<s.clock.mode<<','<<s.clock.playing<<','<<s.clock.speed<<','
                 <<map.hud.expanded<<','<<light.lamps<<','<<light.night<<'\n';
        }
        const auto shot=samples.find(i);
        if(!film.recording() && shot==samples.end())continue;
        const float time=i/30.f;
        render(renderer,s,width,height,time,true);
        if(i==0 || !film.recording())render(renderer,s,width,height,time,true);
        map.draw(width,height);
        if(shot!=samples.end() && !folder.empty())saveScreenshot(folder+shot->second+".ppm",width,height);
        film.save();
    }
    if(map.hud.expanded||s.clock.playing||s.clock.speed!=4||s.clock.hour<6.4f||s.clock.hour>6.65f)
        throw std::runtime_error("Clock controls did not complete their cycle");
    std::cout<<"Clock review passed at "<<s.clock.text()<<"\n";
}
