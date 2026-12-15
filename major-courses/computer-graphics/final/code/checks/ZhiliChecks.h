#pragma once
// 逐层检查三个照片机位、新增几何的实际位置、灯光和从草坪到架空层的可行走连接。
int checkZhiliEvening(){
    auto require=[](bool pass,const char* message){
        if(!pass)throw std::runtime_error(std::string("Zhili evening: ")+message);
    };
    campus::Input table(zhili::directory+"layers.tsv");
    std::string name;
    size_t count=0,total=0,emissive=0;
    std::set<std::string> seen;
    while(table>>name>>count){
        auto vertices=readMesh(zhili::directory+name+".mesh");
        require(vertices.size()==count*3 && count>0 && seen.insert(name).second,"unexpected triangle count");
        for(const auto& v:vertices){
            require(v.p.x>110&&v.p.x<466&&v.p.z>270&&v.p.z<590&&v.p.y>-.5f&&v.p.y<75.f,
                    "geometry outside campus work area");
            require(std::abs(glm::length(v.n)-1.f)<.001f && v.uv.x>=0&&v.uv.x<16777216.f &&
                    v.uv.y>=0&&v.uv.y<192,"invalid normal or material");
            if(int(v.uv.y/16)==3)++emissive;
        }
        total+=count;
    }
    const auto& sites=zhili::sites();
    for(auto n:{"canopy","posts","lamps","l2-plaster","lab-windows","steps","palm-court","road","approach","approach-kerb","gate-furniture"})
        require(seen.count(n)==1,"missing architectural layer");
    require(sites.lights.size()>=60&&sites.trees.size()>=10&&emissive>=1200,"incomplete lamps or planting");
    int cameras=0;
    for(const auto& entry:nav::readScenes()){
        if(entry.type!="view" || std::stoi(entry.id)<ZHILI_AVENUE_NIGHT)continue;
        State s;
        nav::visit(s,entry);
        require(s.clock.mode==2 && s.hideForLake && s.fov>16 && s.fov<90 &&
                zhili::atmosphere(s.position)>.99f,"bad camera or daylight");
        ++cameras;
    }
    require(cameras==3,"missing night destinations");
    const TerrainHeights terrain;
    const WalkSurfaces walking;
    require(!zhili::bridgeAtLanding(true).empty(),"upper guard opening");
    const glm::vec3 ground(305.99615f,2.635f,444.52638f);
    const glm::vec3 landing(312.88181f,6.835f,456.76310f);
    const glm::vec3 deck(316.00178f,6.938f,455.00747f);
    int samples=0;
    float maxStep=0;
    for(bool reverse:{false,true}){
        State a;a.avatar=true;
        a.position=(reverse?deck:ground)+glm::vec3(0,1.8f,0);
        moveAvatar(a,terrain,walking,0,false,false,false,false);
        for(glm::vec3 target:{landing,reverse?ground:deck}){
            glm::vec3 d=target-a.position;
            a.yaw=glm::degrees(std::atan2(d.z,d.x));
            float length=glm::length(glm::vec2(d.x,d.z));
            int steps=int(std::ceil(length/.075f));
            for(int k=0;k<steps;++k){
                const float before=a.motion.support;
                moveAvatar(a,terrain,walking,length/(steps*AvatarMotion::walkSpeed()),true,false,false,false);
                maxStep=std::max(maxStep,std::abs(a.motion.support-before));
                ++samples;
            }
            glm::vec3 foot=a.position-glm::vec3(0,1.8f,0);
            if(glm::distance(foot,target)>.08f){
                std::cerr<<"Stair "<<reverse<<" stopped at "<<foot.x<<","<<foot.y<<","<<foot.z
                         <<" expected "<<target.x<<","<<target.y<<","<<target.z<<"\n";
                return 1;
            }
        }
    }
    require(maxStep<.238f,"stair rise");
    // 再用人物控制器按 7 cm 间距走两条横道、灯廊与台阶前接坡，不能以地形采样替代实际通行。
    auto gate=[](float u,float v){
        const glm::vec2 edge=glm::normalize(glm::vec2(.745f,-.667f));
        return glm::vec2(192.8939f,394.8186f)+u*edge+v*glm::vec2(-edge.y,edge.x);
    };
    int approachSamples=0;
    float change=0;
    auto street=[&](glm::vec2 start,glm::vec2 stop,const char* route){
        for(bool reverse:{false,true}){
            glm::vec2 a=reverse?stop:start,b=reverse?start:stop;
            State s;s.avatar=true;
            s.position=glm::vec3(a.x,terrain.at(a.x,a.y)+AvatarMotion::eyeHeight(),a.y);
            moveAvatar(s,terrain,walking,0,false,false,false,false);
            s.yaw=glm::degrees(std::atan2(b.y-a.y,b.x-a.x));
            int n=int(std::ceil(glm::distance(a,b)/.07f));
            for(int j=1;j<=n;++j){
                const float before=s.motion.support;
                moveAvatar(s,terrain,walking,glm::distance(a,b)/(n*AvatarMotion::walkSpeed()),true,false,false,false);
                const glm::vec2 q(s.position.x,s.position.z);
                const float y=terrain.at(q.x,q.y);
                change=std::max(change,std::abs(s.motion.support-before));
                if(glm::distance(q,glm::mix(a,b,float(j)/n))>.04f || s.motion.support+.04f<y){
                    std::cerr<<route<<" stopped on sample "<<j<<" reverse "<<reverse<<" at "
                             <<q.x<<","<<q.y<<" foot "<<s.motion.support<<" terrain "<<y<<"\n";
                    throw std::runtime_error("South approach is not walkable");
                }
                ++approachSamples;
            }
        }
    };
    street(gate(-22.82f,10.04f),gate(-23.74f,22.71f),"avenue crossing");
    street(gate(22.72f,21.23f),gate(21.01f,32.97f),"east crossing");
    street(gate(-13.7f,8.32f),gate(13.8f,8.32f),"gate arcade");
    const glm::vec2 axis=glm::normalize(glm::vec2(26.55324f,47.188548f));
    const glm::vec2 center(ground.x,ground.z);
    street(center,center+glm::vec2(-axis.y,axis.x)*5.46f,"L2 lower landing");
    require(change<.33f,"approach grading");
    const auto column=gate(4.93f,6.84f);
    require(walking.blocksAvatar({column.x-1,2.13f,column.y},{column.x+1,2.13f,column.y}),
            "missing light post collision");
    std::cout<<"Approach passed: "<<approachSamples<<" samples, max step "<<change<<" m.\n";
    std::cout<<"South evening passed: "<<cameras<<" cameras, "<<total<<" triangles, "
             <<sites.lights.size()<<" lights, "<<sites.trees.size()<<" canopy trees, stair samples "
             <<samples<<", max step "<<maxStep<<" m.\n";
    return 0;
}
