#pragma once
// 从铜环中心向六个轴向采集校内静态模型。每个光照状态首次走近时更新一次，
// 相机移动或环体转动只需改变采样方向。避免将雕塑自身、动态水柱和人物烘入反射。
class CampusProbe {
    static constexpr int side=256;
    GLuint color=0,depth=0,fbo=0;
    int key=-1;
public:
    ~CampusProbe(){
        glDeleteTextures(1,&color);
        glDeleteRenderbuffers(1,&depth);
        glDeleteFramebuffers(1,&fbo);
    }
    GLuint texture(int state)const{return key==state?color:0;}
    template<typename Draw>
    void update(int state,const glm::vec3& center,Draw draw){
        if(key==state)return;
        glActiveTexture(GL_TEXTURE12);
        if(!color){
            glGenTextures(1,&color);
            glBindTexture(GL_TEXTURE_CUBE_MAP,color);
            for(int i=0;i<6;++i)
                glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X+i,0,GL_RGBA16F,side,side,0,GL_RGBA,GL_FLOAT,nullptr);
            glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
            glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_WRAP_R,GL_CLAMP_TO_EDGE);
            glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
            glGenRenderbuffers(1,&depth);
            glBindRenderbuffer(GL_RENDERBUFFER,depth);
            glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH_COMPONENT24,side,side);
            glGenFramebuffers(1,&fbo);
            glBindFramebuffer(GL_FRAMEBUFFER,fbo);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth);
        }
        glBindTexture(GL_TEXTURE_CUBE_MAP,0);
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glViewport(0,0,side,side);
        const glm::vec3 look[]={{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
        const glm::vec3 up[]={{0,-1,0},{0,-1,0},{0,0,1},{0,0,-1},{0,-1,0},{0,-1,0}};
        const auto lens=glm::perspective(glm::radians(90.f),1.f,.20f,420.f);
        for(int i=0;i<6;++i){
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_CUBE_MAP_POSITIVE_X+i,color,0);
            if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
                throw std::runtime_error("Incomplete plaza reflection cubemap");
            draw(glm::lookAt(center,center+look[i],up[i]),center,false,lens,true);
        }
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        glActiveTexture(GL_TEXTURE12);
        glBindTexture(GL_TEXTURE_CUBE_MAP,color);
        glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
        key=state;
    }
};
