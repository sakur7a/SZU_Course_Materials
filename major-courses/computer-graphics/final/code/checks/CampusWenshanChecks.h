#pragma once
// 机位回归独立于普通启动。几何、亮度编码与地形检查不需要窗口。
int checkWenshanEvening(){
    State s;
    resetView(s,WENSHAN_EVENING_VIEW);
    const auto& points=wenshan::sites();
    const TerrainHeights terrain;
    if(!s.lakeLens || glm::length(cameraDirection(s))<.99f ||
       s.position.y<terrain.at(s.position.x,s.position.z)+1.8f ||
       points.lights.size()!=points.posts.size() || points.posts.empty() || points.lights.size()>40)
        throw std::runtime_error("Invalid Wenshan observation point or lights");
    for(const auto* group:{&points.posts,&points.trees}){
        for(const auto& p:*group){
            if(std::abs(p.y-terrain.at(p.x,p.z))>.002f)
                throw std::runtime_error("Floating Wenshan lamp or tree");
        }
    }
    for(size_t i=0;i<points.posts.size();++i){
        const auto pole=points.posts[i],light=points.lights[i];
        if(std::abs(pole.x-light.x)>.001f || std::abs(pole.z-light.z)>.001f || light.y<=pole.y+.5f)
            throw std::runtime_error("Shore lamp is detached from post");
    }
    size_t faces=0,lit=0;
    for(const char* part:{"apartments","glazing","posts","bulbs","trunks","twigs","leaves","reeds"}){
        const auto v=wenshan::mesh(part);
        const bool encoded=std::string(part)=="apartments" || std::string(part)=="glazing";
        if(v.empty() || v.size()%3)throw std::runtime_error("Empty Wenshan geometry");
        faces+=v.size()/3;
        for(size_t i=0;i<v.size();++i){
            const auto& p=v[i];
            if(!std::isfinite(p.p.x+p.p.y+p.p.z+glm::length(p.n)+p.uv.x+p.uv.y) ||
               std::abs(glm::length(p.n)-1.f)>.01f)
                throw std::runtime_error(std::string("Invalid Wenshan vertex: ")+part);
            if(encoded && i%3==0){
                if(p.uv.x<0 || p.uv.x>16777215.f || p.uv.y<0 || p.uv.y>9 ||
                   p.uv!=v[i+1].uv || p.uv!=v[i+2].uv)
                    throw std::runtime_error("Inconsistent window values");
                if(p.uv.y>.5f)++lit;
            }
        }
    }
    if(lit<150)throw std::runtime_error("Unlit lake skyline");
    campus::Input lightmap(wenshan::directory+"lawn.rgba",std::ios::binary);
    std::uint32_t size[2]={};
    lightmap.read(reinterpret_cast<char*>(size),8);
    if(!lightmap || size[0]!=1024 || size[1]!=1024)throw std::runtime_error("Missing west bank lighting");
    std::vector<unsigned char> samples(4*size[0]*size[1]);
    lightmap.read(reinterpret_cast<char*>(samples.data()),samples.size());
    if(!lightmap)throw std::runtime_error("Truncated west bank lighting");
    size_t shadow=0;
    for(size_t i=0;i<samples.size();i+=4){
        if(samples[i+1]>samples[i])throw std::runtime_error("Invalid shore occlusion");
        if(samples[i+1]+10<samples[i])++shadow;
    }
    if(shadow<100)throw std::runtime_error("No tree occlusion along Wenshan shore");
    const auto view=glm::lookAt(s.position,s.position+cameraDirection(s),glm::vec3(0,1,0));
    const auto lens=glm::perspective(glm::radians(45.54f),1702.f/1276.f,.4f,4000.f);
    const auto p=lens*view*glm::vec4(-377,wenshan::waterLevel,190,1);
    const auto st=glm::vec2(p)/p.w*.5f+.5f;
    if(st.x<.61f || st.x>.71f || st.y<.34f || st.y>.42f)
        throw std::runtime_error("Lake terrace moved out of frame");
    resetView(s,6);
    if(s.lakeLens || s.hideForLake)throw std::runtime_error("Lake lens did not reset");
    std::cout<<"Wenshan geometry check: "<<faces<<" triangles, "<<points.posts.size()<<" ground lamps, "
             <<points.trees.size()<<" trees. Terrace center "<<st.x<<","<<1-st.y<<".\n";
    return 0;
}

// 冻结相机，正常重绘三维场景和镜像。原始视频帧从下往上储存，转码时只需反转行序。
void renderWenshanSequence(Renderer& r,GLFWwindow* w,const std::string& review,const std::string& movie){
    int width,height;glfwGetFramebufferSize(w,&width,&height);
    State s;resetView(s,WENSHAN_EVENING_VIEW);
    s.placeNames=false;s.clock.preset(2);
    auto frame=[&](const State& current,float t){
        render(r,current,width,height,t,true);
        if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("Wenshan rendering error");
    };
    frame(s,.0f);glFinish();
    if(!review.empty()){
        auto shot=[&](const char* name,State current,float clock){
            for(int i=0;i<2;++i){frame(current,clock);glFinish();}
            saveScreenshot(review+name+".ppm",width,height);
            std::cout<<"Wenshan "<<name<<" "<<width<<"x"<<height<<"\n"<<std::flush;
        };
        shot("night",s,1.5f);
        shot("wave",s,1.75f);
        State no=s;no.mirrorLake=false;shot("no-mirror",no,1.5f);
        no=s;no.shadows=false;shot("unshaded",no,1.5f);
        no=s;no.contactShading=false;shot("no-bloom",no,1.5f);
        State side=s;side.position.x-=6.2f;side.position.z+=2.3f;side.yaw+=3.8f;
        shot("west",side,1.5f);
        side=s;side.position.x+=6.7f;side.position.z-=2.45f;side.yaw-=3.5f;
        shot("east",side,1.5f);
        for(int id:{33,125,6,135}){
            State other;resetView(other,id);other.placeNames=false;
            for(int mode:{0,1,2}){
                other.clock.preset(mode);
                std::string name="view-"+std::to_string(id)+"-"+std::to_string(mode);
                shot(name.c_str(),other,1.5f);
            }
        }
        return;
    }
    std::ofstream f(movie,std::ios::binary);
    if(!f || width!=1440 || height!=1080)throw std::runtime_error("Cannot start Wenshan video export");
    std::vector<unsigned char> rgb(size_t(width)*height*3);
    glPixelStorei(GL_PACK_ALIGNMENT,1);glReadBuffer(GL_BACK);
    for(int i=0;i<240;++i){
        frame(s,i/30.f);
        glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,rgb.data());
        f.write(reinterpret_cast<const char*>(rgb.data()),rgb.size());
        if(!f || glGetError()!=GL_NO_ERROR)throw std::runtime_error("Incomplete Wenshan movie");
        if(i%30==29)std::cout<<"Wenshan frames "<<i+1<<"/240\n"<<std::flush;
    }
}
