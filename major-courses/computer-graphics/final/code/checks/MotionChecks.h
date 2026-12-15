#pragma once
// 从实景中重放相同的按键流，独立检查位移、对角线、脚底、跳跃与边界。
int checkLocomotion() {
    CampusAvatar::checkClips();
    const TerrainHeights terrain;
    const WalkSurfaces walking;
    auto person=[&](glm::vec3 eye,float yaw) {
        State actor;
        actor.avatar=true;
        actor.position=eye;
        actor.yaw=yaw;
        moveAvatar(actor,terrain,walking,0,false,false,false,false);
        return actor;
    };
    const auto atRoad=[&](){return person({215.f,3.855f,629.65f},0.f);};
    auto distance=[](const State& actor,const State& start) {
        return glm::length(glm::vec2(actor.position.x-start.position.x,actor.position.z-start.position.z));
    };
    auto require=[](bool ok,const char* step) {
        if (!ok) throw std::runtime_error(std::string("Motion test failed: ")+step);
    };
    std::cout<<std::fixed<<std::setprecision(5);
    for (int fps:{15,30,60,144}) {
        const float dt=1.f/fps;
        const State start=atRoad();
        State walk=start,run=start,diagonal=start,jump=start;
        for (int k=0;k<fps;++k) {
            moveAvatar(walk,terrain,walking,dt,true,false,false,false);
            moveAvatar(run,terrain,walking,dt,true,false,false,false,true);
            moveAvatar(diagonal,terrain,walking,dt,true,false,false,true);
        }
        const float walked=distance(walk,start),ran=distance(run,start),cross=distance(diagonal,start);
        std::cout<<"FPS "<<fps<<" walk "<<walked<<" run "<<ran<<" diagonal "<<cross;
        require(std::abs(walked-2.5f)<.01f && std::abs(cross-walked)<.01f,"walk or diagonal speed");
        require(std::abs(ran-6.18f)<.03f && run.motion.runBlend==1.f,"run acceleration");
        jump.motion.requestJump();
        int flightFrames=0;
        for (int k=0;k<fps;++k) {
            if (k==fps/3) jump.motion.requestJump();
            moveAvatar(jump,terrain,walking,dt,false,false,false,false);
            if (jump.motion.airborne) ++flightFrames;
            require(jump.position.y>=jump.motion.support+1.799f,"feet below ground");
        }
        const float duration=(flightFrames+1)*dt;
        std::cout<<" peak "<<jump.motion.peakLift<<" landingFrameTime "<<duration
                 <<" landingError "<<std::abs(jump.position.y-start.position.y)<<"\n";
        require(jump.motion.jumpCount==1 && !jump.motion.airborne,"airborne retrigger");
        require(std::abs(jump.motion.peakLift-.69776f)<.002f && std::abs(duration-.75433f)<=dt+.001f,"jump height or flight time");
        require(jump.position==start.position && jump.motion.verticalSpeed()==0,"stationary landing");
        State moving=run;
        moving.motion.requestJump();
        for(int i=0;i<fps;++i) moveAvatar(moving,terrain,walking,dt,true,false,false,false,true);
        require(!moving.motion.airborne && moving.motion.jumpCount==1,"run jump");
        require(std::abs(distance(moving,run)-6.5f)<.018f,"air momentum");
        require(std::abs(moving.position.y-moving.motion.support-1.8f)<.001f,"support after jump");
    }
    // 松键后不悬停，落地后能重新起跳。两种步行相机共享竖直运动。
    for (bool firstPerson:{false,true}) {
        State actor=atRoad();
        actor.avatar=!firstPerson;
        actor.groundFollow=firstPerson;
        actor.speed=10;
        for (int k=0;k<20;++k) moveAvatar(actor,terrain,walking,1.f/60,true,false,false,false,true);
        actor.motion.requestJump();
        moveAvatar(actor,terrain,walking,1.f/60,true,false,false,false,true);
        const float x=actor.position.x;
        for (int k=0;k<60;++k) moveAvatar(actor,terrain,walking,1.f/60,false,false,false,false);
        require(actor.position.x>x+2.f && !actor.motion.airborne,"momentum after releasing movement");
        actor.motion.requestJump();
        moveAvatar(actor,terrain,walking,.03f,false,false,false,false);
        require(actor.motion.airborne && actor.motion.jumpCount==2,"new press after landing");
        resetView(actor,6);
        require(!actor.motion.airborne && !actor.avatarPlaced && !actor.avatar,"reset cleared airborne state");
    }
    // 角色从元平北梯的一层平台起跳，落点沿用所在楼层。
    const auto routes=readWalkRoutes((std::string(yuanpingRuntime)+"entry-routes.tsv").c_str());
    const auto& stairs=routes.at("north_stairs");
    for (size_t i:{size_t(0),stairs.size()/2,stairs.size()-1}) {
        State actor=person(stairs[i]+glm::vec3(0,AvatarMotion::eyeHeight(),0),0.f);
        actor.motion.requestJump();
        for (int j=0;j<60;++j) moveAvatar(actor,terrain,walking,1.f/60,false,false,false,false);
        require(actor.motion.jumpCount==1 && !actor.motion.airborne &&
                std::abs(actor.motion.support-stairs[i].y)<.005f,"stair layer on landing");
    }
    // 让人物以冲刺速度正对北侧薄栏杆，跳起时也不能穿过防护栏。
    const float z=-719.f;
    auto guard=person({100.f,terrain.at(100,z)+1.8f,z},90.f);
    for (int i=0;i<40;++i) {
        if (i==3) guard.motion.requestJump();
        moveAvatar(guard,terrain,walking,1.f/15,true,false,false,false,true);
    }
    std::cout<<"Fence z="<<guard.position.z<<" pace="<<guard.walkBlend<<"\n";
    require(guard.position.z>z+.6f && guard.position.z< -716.8f && guard.walkBlend==0,"run through fence");
    std::cout<<"Motion check passed.\n";
    return 0;
}
