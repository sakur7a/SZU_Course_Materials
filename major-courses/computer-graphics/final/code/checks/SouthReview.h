#pragma once
// 依次巡览校道、致理楼中庭和致远门。相机在三维空间平移，不使用图片插值或贴片。
void reviewSouth(Renderer& renderer,GLFWwindow* window,const std::string& folder,const std::string& movie){
    int w=0,h=0;
    glfwGetFramebufferSize(window,&w,&h);
    if(w!=1440||h!=1080)throw std::runtime_error("Expected 1440 x 1080 south review framebuffer");
    CampusFilm film(movie,w,h);
    const int frames=180;
    const int views[]={ZHILI_AVENUE_NIGHT,ZHILI_COURT_NIGHT,ZHIYUAN_CANOPY_NIGHT};
    const char* names[]={"avenue","court","gate"};
    for(int clip=0;clip<3;++clip){
        State center;
        resetView(center,views[clip]);
        center.clock.preset(CampusClock::Night);
        center.placeNames=false;
        for(int frame=0;frame<frames;++frame){
            const bool key=frame==0 || frame==frames/2 || frame==frames-1;
            if(!film.recording() && !key)continue;
            float t=2.f*glm::smoothstep(0.f,float(frames),float(frame))-1.f;
            State s=center;
            if(clip==0){
                s.position+=t*glm::vec3(1.83f,.054f,-1.09f);
                s.yaw+=.96f*t;s.pitch+=.39f*t;
            }else if(clip==1){
                s.position+=t*glm::vec3(.92f,.14f,2.32f);
                s.yaw-=.92f*t;s.fov-=1.14f*t;
            }else{
                s.position+=t*glm::vec3(-1.73f,-.046f,.811f);
                s.yaw+=1.97f*t;s.fov+=.24f*t;
            }
            const float seconds=(clip*frames+frame)/30.f;
            render(renderer,s,w,h,seconds,true,false);
            if(frame==0||!film.recording())render(renderer,s,w,h,seconds,true,false);
            if(key&&!folder.empty()){
                const std::string tail=frame==0?"-start":frame==frames/2?"-photo":"-end";
                saveScreenshot(folder+names[clip]+tail+".ppm",w,h);
            }
            film.save();
        }
        std::cout<<"South camera "<<views[clip]<<" complete.\n"<<std::flush;
    }
}
