#pragma once
// 多盏局部光的投影分开存储。摄像机附近优先，远处仍用网格灯光。
// 每层只缓存固定模型。人物或校巴进入光斑时，单独重画这一层的活动部分。
class CampusLampShadows {
    static constexpr int slots=4,side=768;
    GLuint base=0,live=0,sourceFbo=0,targetFbo=0;
    glm::vec4 sources[slots];
    glm::mat4 spaces[slots];
    bool moved[slots]={};
    void allocate(GLuint& id,GLuint& fbo){
        glGenTextures(1,&id);glBindTexture(GL_TEXTURE_2D_ARRAY,id);
        glTexImage3D(GL_TEXTURE_2D_ARRAY,0,GL_DEPTH_COMPONENT24,side,side,slots,0,GL_DEPTH_COMPONENT,GL_FLOAT,nullptr);
        glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_COMPARE_MODE,GL_COMPARE_REF_TO_TEXTURE);
        glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_COMPARE_FUNC,GL_LEQUAL);
        glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        glGenFramebuffers(1,&fbo);glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glFramebufferTextureLayer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,id,0,0);
        glDrawBuffer(GL_NONE);glReadBuffer(GL_NONE);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("Lamp shadow framebuffer incomplete");
    }
public:
    std::vector<glm::vec4> lamps;
    CampusLampShadows(){
        for(auto& p:sources)p=glm::vec4(0);
        for(auto& m:spaces)m=glm::mat4(1.f);
    }
    ~CampusLampShadows(){
        glDeleteTextures(1,&base);glDeleteTextures(1,&live);
        glDeleteFramebuffers(1,&sourceFbo);glDeleteFramebuffers(1,&targetFbo);
    }
    void bind(GLuint program,bool active)const{
        glUniform1i(glGetUniformLocation(program,"localDepth"),13);
        glUniform1i(glGetUniformLocation(program,"lampOcclusion"),active?1:0);
        glActiveTexture(GL_TEXTURE13);
        glBindTexture(GL_TEXTURE_2D_ARRAY,active?live:0);
        if(!active)return;
        glUniform4fv(glGetUniformLocation(program,"shadowLamps[0]"),slots,glm::value_ptr(sources[0]));
        glUniformMatrix4fv(glGetUniformLocation(program,"lampSpace[0]"),slots,GL_FALSE,glm::value_ptr(spaces[0]));
    }
    template<class Draw>
    void update(glm::vec3 eye,glm::vec3 forward,const State& s,glm::vec3 shuttle,const zhili::Students& students,Draw draw){
        std::vector<std::pair<float,size_t>> scores;
        for(size_t i=0;i<lamps.size();++i){
            const glm::vec4 lamp=lamps[i];
            if(lamp.w<6.f)continue; // 地脚灯只照亮周边很小的范围。
            const glm::vec3 delta=glm::vec3(lamp)-eye;
            float distance=glm::length(delta);
            if(distance>71.f || glm::dot(delta,forward)<-lamp.w)continue;
            float score=distance-.24f*glm::dot(delta,forward);
            for(auto& p:sources)if(p==lamp)score*=.89f;
            scores.emplace_back(score,i);
        }
        std::sort(scores.begin(),scores.end());
        if(scores.size()>slots)scores.resize(slots);
        // 保留已入选光源的原有层号，方向变化时无需反复互换整张深度图。
        bool keep[slots]={};
        for(auto& candidate:scores)for(int j=0;j<slots;++j){
            if(sources[j]==lamps[candidate.second]){keep[j]=true;candidate.second=lamps.size();break;}
        }
        if(!live){
            glActiveTexture(GL_TEXTURE13);
            allocate(base,sourceFbo);allocate(live,targetFbo);
            glBindTexture(GL_TEXTURE_2D_ARRAY,0);
        }
        glViewport(0,0,side,side);
        int next=0;
        for(int i=0;i<slots;++i){
            if(!keep[i]){
                while(next<int(scores.size()) && scores[next].second==lamps.size())++next;
                if(next==int(scores.size())){sources[i]=glm::vec4(0);continue;}
                sources[i]=lamps[scores[next++].second];
            }
            const glm::vec3 origin(sources[i]);
            const float r=sources[i].w;
            const bool moving=(s.avatar && glm::distance(s.position,origin)<r+2.f) || glm::distance(shuttle,origin)<r+6.f ||
                              students.nearLamp(origin,r);
            if(keep[i] && !moving && !moved[i])continue;
            glBindFramebuffer(GL_FRAMEBUFFER,sourceFbo);
            glFramebufferTextureLayer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,base,0,i);
            if(!keep[i]){
                // 向下的广角灯锥，与着色器衰减范围统一。四周掠射角过大时淡出。
                spaces[i]=glm::perspective(2.f*std::atan(3.15f),1.f,.17f,r)*
                    glm::lookAt(origin,origin-glm::vec3(0,1,0),glm::vec3(0,0,1));
                glClear(GL_DEPTH_BUFFER_BIT);
                draw(spaces[i],origin,false);
            }
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER,targetFbo);
            glFramebufferTextureLayer(GL_DRAW_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,live,0,i);
            glBlitFramebuffer(0,0,side,side,0,0,side,side,GL_DEPTH_BUFFER_BIT,GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER,targetFbo);
            if(moving)draw(spaces[i],origin,true);
            moved[i]=moving;
        }
    }
};
