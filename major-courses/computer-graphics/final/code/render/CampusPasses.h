#pragma once
// 按主光投影、局部阴影、平面镜像、主相机与后处理的顺序绘制。
void movingShadowCasters(Renderer& r,const State& s) {
    const glm::mat4 root(1.0f);
    wenshanSwans(r,root,s);
    drawAvatar(r,s);
    r.students.draw(r);
    if (r.buildings.kaifengAsset)
        r.buildings.kaifengAsset->draw(r.depth,true,root,s.kaifengDoor*r.buildings.kaifengAsset->maximumAngle(),
                             "entry_glass",false,{},3,CampusAsset::Geometry::animated);
    else
        kaifengDoorLeaves(r,root,s);
    if (r.buildings.lideAsset) r.buildings.lideAsset->draw(r.depth,true,root,s.lideAngle);
    armillary(r,armillaryPlaza(r,root),s);
    bus(r,root,s);
}

void render(Renderer& r,const State& state,int width,int height,float seconds,bool cacheShadows,bool showLabels=true) {
    const campusLight::Sun lighting(state.clock.hour);
    const glm::vec3 sun=lighting.direction;
    glm::vec3 eye=state.position, direction=cameraDirection(state);
    if (state.avatar) {
        if (!r.avatar) {
            r.avatar.reset(new CampusAvatar());
        }
        r.avatarPose=&r.avatar->sample(state.idleTime/2.4f,state.gaitPhase,state.walkBlend,state.motion);
        const glm::vec3 target(state.position.x,state.avatarCameraY-.82f,state.position.z);
        State orbit=state;
        orbit.pitch=glm::clamp(orbit.pitch,-75.0f,18.0f);
        eye=target-cameraDirection(orbit)*state.avatarDistance;
        eye.y=std::max(eye.y,r.heights.at(eye.x,eye.z)+.38f);
        direction=glm::normalize(target-eye);
    }
    r.students.update(seconds,eye,r.heights,r.walking);
    // 两级正交光空间。全景层随主光重建，近景层按相机前方区域吸附到稳定网格，
    // 让树影在移动时不“游动”，同时给观察者附近的接触阴影留出更高分辨率。
    const float rise=std::max(0.f,eye.y-r.heights.at(eye.x,eye.z));
    const float shadowRadius=rise<9?32.f:rise<30?64.f:rise<65?128.f:rise<130?220.f:rise<350?360.f:850.f;
    const float advance=direction.y<-.02f?std::min(rise/-direction.y,shadowRadius*.53f):shadowRadius*.45f;
    glm::vec3 focus=eye+direction*advance;
    const float grid=shadowRadius*.125f;
    focus=glm::floor(focus/grid+.5f)*grid;
    const auto lightProjection=[&](glm::vec3 p,float radius){
        return glm::ortho(-radius,radius,-radius,radius,1.f,3000.f)*
               glm::lookAt(p+sun*1500.f,p,glm::vec3(0,1,0));
    };
    const float lakeWeight=wenshan::atmosphere(eye);
    const float southNight=zhili::atmosphere(eye)*lighting.night;
    r.lakeVista.exposure=lighting.night*lakeWeight;
    r.lakeVista.detailed=lakeWeight>.015f;
    r.streetLayer.eye=focus;
    r.lightSpace=lightProjection(focus,shadowRadius);
    const bool localOcclusion=state.shadows && state.lampShadows && lighting.lamps>0;
    if(state.shadows){
        r.depthPass=true;
        glEnable(GL_DEPTH_TEST);glUseProgram(r.depth);
        glEnable(GL_POLYGON_OFFSET_FILL);glPolygonOffset(1.04f,1.5f);
        const GLint lightUniform=glGetUniformLocation(r.depth,"lightSpace");
        const int farKey=state.clock.cacheKey(12);
        r.wideLighting=state.clock.mode;
        if(r.wideTimeKey!=farKey){
            // 远处的建筑、架空层、树木和地形只缓存固定几何，动态物体走近景层。
            r.wideSpace=lightProjection({0,20,0},1170.f);
            glBindFramebuffer(GL_FRAMEBUFFER,r.wideFbo);
            glViewport(0,0,WIDE_SHADOW_SIZE,WIDE_SHADOW_SIZE);glClear(GL_DEPTH_BUFFER_BIT);
            glUniformMatrix4fv(lightUniform,1,GL_FALSE,glm::value_ptr(r.wideSpace));
            visibleVolume.set(r.wideSpace);
            r.prepareTrees({0,4000,0},r.wideSpace);
            r.widePass=true;
            world(r,state,false);
            r.widePass=false;
            if(r.buildings.lideAsset)r.buildings.lideAsset->draw(r.depth,true,glm::mat4(1),0,nullptr,false,{},3,CampusAsset::Geometry::fixed);
            r.wideTimeKey=farKey;
            r.staticShadowReady=false;
        }
        glViewport(0,0,SHADOW_SIZE,SHADOW_SIZE);
        visibleVolume.set(r.lightSpace);
        glUniformMatrix4fv(lightUniform,1,GL_FALSE,glm::value_ptr(r.lightSpace));
        // 树木的投影 LOD 也使用量化中心；同一缓存键对应完全相同的网格。
        if(cacheShadows){
            if(!r.staticShadowReady || r.shadowView!=r.lightSpace){
                glBindFramebuffer(GL_FRAMEBUFFER,r.staticShadowFbo);
                glClear(GL_DEPTH_BUFFER_BIT);
                r.prepareTrees(focus,r.lightSpace);
                world(r,state,false);
                r.shadowView=r.lightSpace;
                r.staticShadowReady=true;
            }else ++r.staticShadowReuses;
            glBindFramebuffer(GL_READ_FRAMEBUFFER,r.staticShadowFbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER,r.shadowFbo);
            glBlitFramebuffer(0,0,SHADOW_SIZE,SHADOW_SIZE,0,0,SHADOW_SIZE,SHADOW_SIZE,GL_DEPTH_BUFFER_BIT,GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER,r.shadowFbo);
            movingShadowCasters(r,state);
        }else{
            glBindFramebuffer(GL_FRAMEBUFFER,r.shadowFbo);
            glClear(GL_DEPTH_BUFFER_BIT);
            r.prepareTrees(focus,r.lightSpace);
            world(r,state);
            r.staticShadowReady=false;
        }
        if(localOcclusion){
            const auto shuttle=r.shuttleRoute.pose(state.busDistance,r.heights);
            r.lampDepthPass=true;
            r.localShadows.update(eye,direction,state,shuttle.position,r.students,[&](const glm::mat4& space,glm::vec3 origin,bool moving){
                glUniformMatrix4fv(lightUniform,1,GL_FALSE,glm::value_ptr(space));
                visibleVolume.set(space);
                if(moving){
                    drawAvatar(r,state);
                    r.students.draw(r);
                    bus(r,glm::mat4(1),state);
                }else{
                    r.prepareTrees(origin,space);
                    r.streetLayer.eye=origin;
                    world(r,state,false);
                }
            });
            r.lampDepthPass=false;
        }
        glDisable(GL_POLYGON_OFFSET_FILL);
    }

    r.depthPass = false;
    glm::mat4 view = glm::lookAt(eye,eye+direction,glm::vec3(0,1,0));
    const float vfov=state.avatar||state.groundFollow?52.f:state.fov;
    glm::mat4 projection = glm::perspective(glm::radians(vfov),float(width)/float(std::max(height,1)),.4f,4000.0f);
    float lakeHeight=0.0f;
    // 水池和湖岸标高不同，分别通过自己的裁剪平面反射，防止同时入镜时一处失去倒影。
    const glm::vec3 plazaCenter=glm::vec3(armillaryPlaza(r,glm::mat4(1))[3]);
    const float basinY=plazaCenter.y+tianren::waterY;
    const glm::vec3 toBasin=plazaCenter-eye;
    bool fountainVisible=glm::length(toBasin)<32.f && glm::dot(direction,toBasin)>glm::length(toBasin)*.64f-3.6f;
    bool reflectBasin=false,reflectLake=false;
    const bool viewOfLake=state.mirrorLake && r.campusWater.visibleInPreviousFrame()
        && r.campusWater.choosePlane(projection*view,eye.y,lakeHeight);
    const bool viewOfBasin=fountainVisible && r.fountainMirror.visibleInPreviousFrame() && eye.y>basinY+.1f;
    float mirrorHeight=0;

    const int probeKey=state.clock.cacheKey(30)*2+int(state.shadows);
    auto drawView = [&](const glm::mat4& activeView,const glm::vec3& activeEye,bool reflected,
                         const glm::mat4& lens,bool probe) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glDisable(GL_DEPTH_TEST); glUseProgram(r.sky);
        // 由实际相机射线取天空颜色，镜像视图也使用对应的地平线。
        const glm::mat4 skyRay=glm::inverse(lens*glm::mat4(glm::mat3(activeView)));
        glUniformMatrix4fv(glGetUniformLocation(r.sky,"skyRay"),1,GL_FALSE,glm::value_ptr(skyRay));
        lighting.bind(r.sky);
        glUniform1f(glGetUniformLocation(r.sky,"southNight"),southNight);
        glUniform1f(glGetUniformLocation(r.sky,"lakeNight"),r.lakeVista.exposure);
        glUniform1f(glGetUniformLocation(r.sky,"timeSeconds"),seconds);
        glBindVertexArray(r.emptyVao); glDrawArrays(GL_TRIANGLES,0,3);
        glEnable(GL_DEPTH_TEST); glUseProgram(r.scene);
        glUniformMatrix4fv(glGetUniformLocation(r.scene,"view"),1,GL_FALSE,glm::value_ptr(activeView));
        glUniformMatrix4fv(glGetUniformLocation(r.scene,"projection"),1,GL_FALSE,glm::value_ptr(lens));
        glUniformMatrix4fv(glGetUniformLocation(r.scene,"lightSpace"),1,GL_FALSE,glm::value_ptr(r.lightSpace));
        lighting.bind(r.scene);
        glUniform1f(glGetUniformLocation(r.scene,"southNight"),southNight);
        glUniform1f(glGetUniformLocation(r.scene,"lakeNight"),r.lakeVista.exposure);
        glUniform1i(glGetUniformLocation(r.scene,"lakeBackdrop"),r.lakeVista.detailed?1:0);
        glUniform1i(glGetUniformLocation(r.scene,"mirrorPass"),reflected?1:0);
        const auto& shore=wenshan::sites().lights;
        int count=r.lakeVista.exposure>0.f?int(std::min<size_t>(40,shore.size())):0;
        glUniform1i(glGetUniformLocation(r.scene,"shoreLightCount"),count);
        if(count)glUniform4fv(glGetUniformLocation(r.scene,"shoreLights[0]"),count,glm::value_ptr(shore[0]));
        glUniformMatrix4fv(glGetUniformLocation(r.scene,"wideSpace"),1,GL_FALSE,glm::value_ptr(r.wideSpace));
        glUniform3fv(glGetUniformLocation(r.scene,"plazaCenter"),1,glm::value_ptr(plazaCenter));
        glUniform1i(glGetUniformLocation(r.scene,"finishMaps"),8);
        glUniform1i(glGetUniformLocation(r.scene,"finishTextures"),state.finishTextures?1:0);
        // 西岸花池的点光源在水面形成随波纹变化的狭长反光。
        const auto& bank=campusLight::fixtures().bank;
        glUniform4fv(glGetUniformLocation(r.scene,"bankLamps[0]"),GLsizei(bank.size()),glm::value_ptr(bank.front()));
        glUniform1i(glGetUniformLocation(r.scene,"wideShadow"),9);
        glUniform1i(glGetUniformLocation(r.scene,"lampGrid"),10);
        glUniform3fv(glGetUniformLocation(r.scene,"eyePosition"),1,glm::value_ptr(activeEye));
        glUniform1f(glGetUniformLocation(r.scene,"timeSeconds"),seconds);
        glUniform1i(glGetUniformLocation(r.scene,"shadowsEnabled"),state.shadows ? 1 : 0);
        glUniform1i(glGetUniformLocation(r.scene,"colorTexture"),0);
        glUniform1i(glGetUniformLocation(r.scene,"shadowMap"),1);
        glUniform1f(glGetUniformLocation(r.scene,"shadowTexelMeters"),2.f*shadowRadius/SHADOW_SIZE);
        glUniform1i(glGetUniformLocation(r.scene,"groundDetail"),3);
        glUniform1i(glGetUniformLocation(r.scene,"lakeReflection"),4);
        glUniform1i(glGetUniformLocation(r.scene,"shoreDistance"),5);
        glUniform1i(glGetUniformLocation(r.scene,"curbDistance"),6);
        glUniform1i(glGetUniformLocation(r.scene,"understory"),7);
        glUniform1i(glGetUniformLocation(r.scene,"reflectionAvailable"),reflectLake && !reflected ? 1 : 0);
        glUniform1f(glGetUniformLocation(r.scene,"reflectionHeight"),reflected?mirrorHeight:lakeHeight);
        glUniform1i(glGetUniformLocation(r.scene,"basinReflection"),11);
        glUniform1i(glGetUniformLocation(r.scene,"basinAvailable"),reflectBasin&&!reflected?1:0);
        glUniform2f(glGetUniformLocation(r.scene,"inverseViewport"),1.0f/width,1.0f/height);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D,r.shadowTexture);
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D,r.groundDetail);
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D,reflectLake && !reflected ? r.campusWater.reflectionColor : 0);
        glActiveTexture(GL_TEXTURE5); glBindTexture(GL_TEXTURE_2D,r.shoreDistance);
        glActiveTexture(GL_TEXTURE6); glBindTexture(GL_TEXTURE_2D,r.curbDistance);
        glActiveTexture(GL_TEXTURE7); glBindTexture(GL_TEXTURE_2D,r.understory);
        glActiveTexture(GL_TEXTURE8); glBindTexture(GL_TEXTURE_2D_ARRAY,r.finishArray);
        glActiveTexture(GL_TEXTURE9); glBindTexture(GL_TEXTURE_2D,r.wideTexture);
        glActiveTexture(GL_TEXTURE10); glBindTexture(GL_TEXTURE_2D,r.lampTable);
        glActiveTexture(GL_TEXTURE11);glBindTexture(GL_TEXTURE_2D,reflectBasin&&!reflected?r.fountainMirror.reflectionColor:0);
        const GLuint cube=(!probe && state.metalProbe)?r.bronzeProbe.texture(probeKey):0;
        glUniform1i(glGetUniformLocation(r.scene,"plazaEnvironment"),12);
        glUniform1i(glGetUniformLocation(r.scene,"hasEnvironment"),cube?1:0);
        glActiveTexture(GL_TEXTURE12);glBindTexture(GL_TEXTURE_CUBE_MAP,cube);
        r.localShadows.bind(r.scene,localOcclusion && !probe);
        glUniform1i(glGetUniformLocation(r.scene,"shoreLightMap"),14);
        glActiveTexture(GL_TEXTURE14);glBindTexture(GL_TEXTURE_2D,r.lakeVista.grassLight);
        if (reflected) { glEnable(GL_CLIP_DISTANCE0); glFrontFace(GL_CW); }
        if(!reflected)visibleVolume.set(lens*activeView);
        r.streetLayer.eye=probe?activeEye:eye;
        r.prepareTrees(probe?activeEye:eye,visibleVolume.clip);
        r.reflectionPass=reflected||probe;
        world(r,state,!probe);
        r.reflectionPass=false;
        if (reflected) { glDisable(GL_CLIP_DISTANCE0); glFrontFace(GL_CCW); }
    };
    if(state.metalProbe && glm::length(toBasin)<54.f)
        r.bronzeProbe.update(probeKey,plazaCenter+glm::vec3(0,tianren::spindleHeight,0),drawView);
    auto reflect=[&](LakeSurface& plane,float y){
        if(!plane.beginReflection(width,height,&plane==&r.campusWater && r.lakeVista.exposure>.05f))return false;
        mirrorHeight=y;
        glm::mat4 mirror(1.f);
        mirror[1][1]=-1.f;mirror[3][1]=2*y;
        const glm::mat4 mirroredView=view*mirror;
        glm::mat4 clip=projection*mirroredView;
        const bool basin=&plane==&r.fountainMirror;
        {
            // 裁剪到池面投影的外接矩形。额外留出水面法线扰动的采样宽度。
            glm::vec2 lo(1.f),hi(-1.f);
            if(!basin && !plane.screenRect(projection*view,y,lo,hi))return false;
            if(basin)for(int k=0;k<48;++k){
                const glm::vec3 dir=tianren::radial(2*PI*k/48);
                const glm::vec4 q=clip*glm::vec4(plazaCenter.x+dir.x*3.31f,y,plazaCenter.z+dir.z*3.31f,1.f);
                if(q.w<.4f){lo=glm::vec2(-1);hi=glm::vec2(1);break;}
                lo=glm::min(lo,glm::vec2(q)/q.w);
                hi=glm::max(hi,glm::vec2(q)/q.w);
            }
            const glm::vec2 margin=basin?glm::vec2(.072f):glm::vec2(.14f,.105f);
            lo=glm::max(lo-margin,glm::vec2(-1));
            hi=glm::min(hi+margin,glm::vec2(1));
            if(hi.x<=lo.x || hi.y<=lo.y)return false;
            glm::mat4 crop(1.f);
            crop[0][0]=2/(hi.x-lo.x);crop[1][1]=2/(hi.y-lo.y);
            crop[3][0]=-(hi.x+lo.x)/(hi.x-lo.x);crop[3][1]=-(hi.y+lo.y)/(hi.y-lo.y);
            clip=crop*clip;
            GLint viewport[4]={};glGetIntegerv(GL_VIEWPORT,viewport);
            int x=int((lo.x+1)*.5f*viewport[2]),z=int((lo.y+1)*.5f*viewport[3]);
            glEnable(GL_SCISSOR_TEST);
            glScissor(x,z,int(std::ceil((hi.x+1)*.5f*viewport[2]))-x,int(std::ceil((hi.y+1)*.5f*viewport[3]))-z);
        }
        visibleVolume.set(clip,y);
        drawView(mirroredView,glm::vec3(eye.x,2*y-eye.y,eye.z),true,projection,false);
        glDisable(GL_SCISSOR_TEST);
        return true;
    };
    if(viewOfLake)reflectLake=reflect(r.campusWater,lakeHeight);
    if(viewOfBasin)reflectBasin=reflect(r.fountainMirror,basinY);
    glBindFramebuffer(GL_FRAMEBUFFER,0); glViewport(0,0,width,height);
    drawView(view,eye,false,projection,false);
    if(state.contactShading)r.contact.draw(width,height,projection,r.emptyVao,lighting,state.shadows,r.lakeVista.exposure,southNight);
    visibleVolume.enabled=false;
    r.placeLabels.draw(projection*view,eye,width,height,showLabels&&state.placeNames&&!state.hideForLake);
}
