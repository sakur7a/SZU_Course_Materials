#pragma once
// 用同一个控制器驱动固定输入回放。基础检查保留 7 秒、210 个样本和 14 张关键帧。
// 带 --hud 时增加环绕镜头和罗盘交互，最后由全图实际跳转到文山湖夜景。
void reviewMotion(Renderer& renderer,GLFWwindow* window,const std::string& folder,
                  const std::string& movie,bool withMap) {
    int width=0,height=0;
    glfwGetFramebufferSize(window,&width,&height);
    if(width!=1280 || height!=800)throw std::runtime_error("Expected 1280 x 800 movement review");
    std::ofstream track;
    CampusFilm film(movie,width,height);
    if(!folder.empty()){
        track.open(folder+(withMap?"tour.csv":"motion.csv"));
        if(!track)throw std::runtime_error("Cannot write movement review");
        track<<"t,x,y,z,support,speed,airborne,jumps,runBlend,gaitPhase\n"<<std::setprecision(9);
    }
    State player;
    player.avatar=true;
    player.placeNames=false;
    player.position={215.f,3.855f,629.65f};
    player.yaw=0;
    player.clock.preset(0);
    moveAvatar(player,renderer.heights,renderer.walking,0,false,false,false,false);
    const std::map<int,std::string> basic={{0,"idle"},{28,"walk"},{48,"accelerate"},{53,"run"},
        {62,"run-next"},{70,"rise"},{77,"jump"},{84,"fall"},{91,"land"},{112,"resume"},
        {139,"stop"},{161,"hop"},{175,"recover"},{192,"rest"}};
    const std::map<int,std::string> guided={{0,"start"},{32,"walk-back"},{68,"walk-side"},{99,"accelerate"},
        {111,"run"},{119,"stride"},{131,"swing"},{151,"jump"},{162,"land"},{191,"follow"},
        {236,"walk-return"},{264,"hover"},{285,"zoom"},{307,"campus"},{333,"landmarks"},{404,"night"}};
    const auto& shots=withMap?guided:basic;
    auto& map=navigation(window);
    auto at=[&](glm::vec2 point){map.motion(point.x*map.unit,point.y*map.unit);};
    auto click=[&](){map.click(true);map.click(false);};
    if(withMap){map.open(false);at({0,0});}
    for(int i=0;i<(withMap?420:210);++i){
        const float t=i/30.f;
        if(i>0 && (!withMap || i<300)){
            if(withMap?i==139:i==66 || i==150)player.motion.requestJump();
            const bool move=withMap?(i>12 && i<=244):(i>10 && i<=125);
            const bool run=withMap?(i>93 && i<=217):(i>40 && i<=111);
            moveAvatar(player,renderer.heights,renderer.walking,1.f/30,move,false,false,false,run);
        }
        const auto& m=player.motion;
        if(track.is_open() && (!withMap || i<300)){
            track<<t<<','<<player.position.x<<','<<player.position.y-AvatarMotion::eyeHeight()<<','
                 <<player.position.z<<','<<m.support<<','<<glm::length(m.velocity)<<','<<m.airborne
                 <<','<<m.jumpCount<<','<<m.runBlend<<','<<player.gaitPhase<<'\n';
        }
        // 观察镜头绕行，不扭转人物的行进方向。
        State view=player;
        view.yaw=-76.f-43.f*glm::smoothstep(2.8f,6.6f,t);
        view.pitch=-8.f;
        view.avatarDistance=3.55f;
        if(withMap){
            if(i<300){
                const float orbit=glm::smoothstep(.45f,2.85f,t)-glm::smoothstep(5.36f,7.98f,t);
                view.yaw=-85.f*orbit;
                view.pitch=-13.f+6.f*orbit;
                view.avatarDistance=4.18f-.74f*orbit;
                map.state=view;
            }
            if(i==259)at(map.dialCenter());
            if(i==272 || i==278)map.wheel(1.f);
            if(i==291)map.wheel(-2.f);
            if(i==300){click();at({0,0});}
            if(i==323){at(map.tabButton(4).center());click();}
            if(i==330){
                auto item=std::find_if(map.pins.begin(),map.pins.end(),
                    [&](const nav::Map::Pin& pin){return map.entries[pin.id].name==u8"文山湖夜景";});
                if(item==map.pins.end())throw std::runtime_error("Missing night destination");
                at(item->rect.center());
            }
            if(i==350){
                click();at({0,0});
                if(map.opened || map.state.clock.mode!=2 || !map.state.lakeLens)
                    throw std::runtime_error("Compass did not lead to Wenshan Lake");
            }
            if(i>=350)map.state.yaw=-148.56f-3.f*glm::smoothstep(11.7f,14.f,t);
            view=map.state;
        }
        const auto shot=shots.find(i);
        if(shot==shots.end()&&!film.recording())continue;
        if(!withMap||!map.opened) {
            render(renderer,view,width,height,t,true);
            if(i==0)render(renderer,view,width,height,t,true);
        }else{
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            glViewport(0,0,width,height);
        }
        if(withMap)map.draw(width,height);
        if(shot!=shots.end()&&!folder.empty())saveScreenshot(folder+shot->second+".ppm",width,height);
        film.save();
    }
    std::cout<<"Motion review: "<<player.motion.jumpCount<<" jumps, x="<<player.position.x
             <<" z="<<player.position.z<<", peak="<<player.motion.peakLift<<"\n";
}
