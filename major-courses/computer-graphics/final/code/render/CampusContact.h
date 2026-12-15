#pragma once
// 先从真实三维画面取深度，再在半分辨率上生成近距离遮蔽和高亮缓冲。
// 只处理三维主视图。地图、文字和操作按钮在合成之后绘制，避免文字被染色。
class CampusContact {
    GLuint influence=0,combine=0,color=0,depth=0,indirect=0,fbo=0;
    int w=0,h=0;
    void allocate(GLuint& id,int width,int height,bool z,bool mip=false){
        if(!id)glGenTextures(1,&id);
        glBindTexture(GL_TEXTURE_2D,id);
        glTexImage2D(GL_TEXTURE_2D,0,z?GL_DEPTH_COMPONENT24:GL_RGBA8,width,height,0,
                     z?GL_DEPTH_COMPONENT:GL_RGBA,z?GL_UNSIGNED_INT:GL_UNSIGNED_BYTE,nullptr);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,z?GL_NEAREST:mip?GL_LINEAR_MIPMAP_LINEAR:GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,z?GL_NEAREST:GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        if(mip)glGenerateMipmap(GL_TEXTURE_2D);
    }
public:
    CampusContact(){
        influence=loadShaderProgram("shaders/sky.vert.glsl","shaders/contact.frag.glsl");
        combine=loadShaderProgram("shaders/sky.vert.glsl","shaders/composite.frag.glsl");
        glGenFramebuffers(1,&fbo);
    }
    ~CampusContact(){
        GLuint t[]={color,depth,indirect};
        glDeleteTextures(3,t);glDeleteFramebuffers(1,&fbo);
        glDeleteProgram(influence);glDeleteProgram(combine);
    }
    void draw(int width,int height,const glm::mat4& projection,GLuint vao,const campusLight::Sun& lighting,bool shadows,float lakeNight,float southNight){
        glActiveTexture(GL_TEXTURE0);
        const int halfW=(width+1)/2,halfH=(height+1)/2;
        if(w!=width||h!=height){
            allocate(color,width,height,false);
            allocate(depth,width,height,true);
            allocate(indirect,halfW,halfH,false,true);
            glBindFramebuffer(GL_FRAMEBUFFER,fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,indirect,0);
            if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
                throw std::runtime_error("Campus light composition buffer incomplete");
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            w=width;h=height;
        }
        glReadBuffer(GL_BACK);
        glDisable(GL_DEPTH_TEST);glDepthMask(GL_FALSE);
        glBindVertexArray(vao);
        glBindTexture(GL_TEXTURE_2D,color);
        glCopyTexSubImage2D(GL_TEXTURE_2D,0,0,0,0,0,w,h);
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,depth);
        glCopyTexSubImage2D(GL_TEXTURE_2D,0,0,0,0,0,w,h);
        auto setInput=[&](GLuint p){
            glUseProgram(p);
            glUniform1i(glGetUniformLocation(p,"sceneColor"),0);
            glUniform1i(glGetUniformLocation(p,"sceneDepth"),1);
            glUniform2f(glGetUniformLocation(p,"skyMix"),lighting.warm,lighting.night);
            glUniform1f(glGetUniformLocation(p,"lakeNight"),lakeNight);
            glUniform1f(glGetUniformLocation(p,"southNight"),southNight);
            glUniform1i(glGetUniformLocation(p,"useContact"),shadows);
            glUniform2f(glGetUniformLocation(p,"viewScale"),1.f/projection[0][0],1.f/projection[1][1]);
            glUniform2f(glGetUniformLocation(p,"depthParams"),projection[3][2],projection[2][2]);
        };
        glBindFramebuffer(GL_FRAMEBUFFER,fbo);
        glViewport(0,0,halfW,halfH);
        setInput(influence);glDrawArrays(GL_TRIANGLES,0,3);
        glBindFramebuffer(GL_FRAMEBUFFER,0);glViewport(0,0,width,height);
        glActiveTexture(GL_TEXTURE2);glBindTexture(GL_TEXTURE_2D,indirect);glGenerateMipmap(GL_TEXTURE_2D);
        setInput(combine);
        glUniform1i(glGetUniformLocation(combine,"indirectLight"),2);
        glDrawArrays(GL_TRIANGLES,0,3);
        glActiveTexture(GL_TEXTURE0);glEnable(GL_DEPTH_TEST);glDepthMask(GL_TRUE);
    }
};
