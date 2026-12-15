#pragma once
// 管理可见水域、投影面积和镜像缓冲。
// 水域可能处于不同高程。每帧只反射画面中最显著的一组平面。
class LakeSurface {
    std::map<float,std::vector<glm::vec3>> planes;
    GLuint framebuffer=0, depth=0, visibilityQuery=0;
    int targetWidth=0, targetHeight=0;
    bool floatingPoint=false;
    bool visibilityPending=false, waterWasVisible=true;

public:
    Mesh mesh;
    GLuint reflectionColor=0;

    explicit LakeSurface(const std::vector<Vertex>& vertices) : mesh(vertices) {
        glGenQueries(1,&visibilityQuery);
        for (size_t i=0;i+2<vertices.size();i+=3) {
            auto& plane=planes[vertices[i].p.y];
            for (int j=0;j<3;++j) plane.push_back(vertices[i+j].p);
        }
    }

    ~LakeSurface() {
        glDeleteFramebuffers(1,&framebuffer);
        glDeleteRenderbuffers(1,&depth);
        glDeleteTextures(1,&reflectionColor);
        glDeleteQueries(1,&visibilityQuery);
    }

    bool visibleInPreviousFrame() {
        if (visibilityPending) {
            GLuint ready=0;
            glGetQueryObjectuiv(visibilityQuery,GL_QUERY_RESULT_AVAILABLE,&ready);
            if (ready) {
                GLuint visible=0;
                glGetQueryObjectuiv(visibilityQuery,GL_QUERY_RESULT,&visible);
                waterWasVisible=visible!=0;
                visibilityPending=false;
            }
        }
        return waterWasVisible;
    }

    bool beginVisibilityQuery() {
        if (visibilityPending) return false;
        glBeginQuery(GL_ANY_SAMPLES_PASSED,visibilityQuery);
        return true;
    }

    void endVisibilityQuery() {
        glEndQuery(GL_ANY_SAMPLES_PASSED);
        visibilityPending=true;
    }

    bool choosePlane(const glm::mat4& vp, float eyeHeight, float& height) const {
        float largest=.0025f;
        for (const auto& plane:planes) {
            float rise=eyeHeight-plane.first;
            if (rise<.30f || rise>=190.0f) continue;
            float score=0;
            const auto& p=plane.second;
            for (size_t i=0;i<p.size();i+=3) {
                glm::vec4 a=vp*glm::vec4(p[i],1), b=vp*glm::vec4(p[i+1],1), c=vp*glm::vec4(p[i+2],1);
                if (std::max(a.w,std::max(b.w,c.w))<=.4f) continue;
                glm::vec2 x=glm::vec2(a)/std::max(a.w,.4f), y=glm::vec2(b)/std::max(b.w,.4f), z=glm::vec2(c)/std::max(c.w,.4f);
                glm::vec2 extent=glm::min(glm::vec2(1),glm::max(x,glm::max(y,z)))
                    - glm::max(glm::vec2(-1),glm::min(x,glm::min(y,z)));
                score+=std::max(0.0f,extent.x)*std::max(0.0f,extent.y);
            }
            score*=1.0f-rise/230.0f;
            if (score>largest) { largest=score; height=plane.first; }
        }
        return largest>.0025f;
    }

    // 在齐次空间按五个裁剪面截断水面三角形，再求可见水域的最小屏幕矩形。
    // 先裁剪再除 w，避免镜头后方的湖岸撑满整个倒影通道。
    bool screenRect(const glm::mat4& vp,float height,glm::vec2& lo,glm::vec2& hi)const{
        auto it=planes.find(height);
        if(it==planes.end())return false;
        auto distance=[](const glm::vec4& v,int edge){
            if(edge==0)return v.w-.4f;
            return v.w+(edge%2?1.f:-1.f)*v[(edge-1)/2];
        };
        const auto& points=it->second;
        for(size_t start=0;start+2<points.size();start+=3){
            glm::vec4 p[12],q[12];
            int count=3;
            for(int j=0;j<3;++j)p[j]=vp*glm::vec4(points[start+j],1);
            for(int edge=0;edge<5 && count>0;++edge){
                int kept=0;
                for(int j=0;j<count;++j){
                    const auto& a=p[(j+count-1)%count];const auto& b=p[j];
                    float x=distance(a,edge),y=distance(b,edge);
                    if((x<0)!=(y<0))q[kept++]=glm::mix(a,b,x/(x-y));
                    if(y>=0)q[kept++]=b;
                }
                count=kept;std::copy(q,q+count,p);
            }
            for(int j=0;j<count;++j){
                glm::vec2 ndc=glm::vec2(p[j])/p[j].w;
                lo=glm::min(lo,ndc);hi=glm::max(hi,ndc);
            }
        }
        return lo.x<hi.x&&lo.y<hi.y;
    }

    bool beginReflection(int width,int height,bool hdr=false) {
        // 文山湖夜间保留高亮窗灯的能量，水面着色后再压缩亮度。
        const float scale=hdr?std::min(1.f,2048.f/std::max(width,height)):std::min(.5f,960.f/std::max(width,height));
        const int w=std::max(1,int(width*scale)), h=std::max(1,int(height*scale));
        if (!framebuffer) {
            glGenFramebuffers(1,&framebuffer);
            glGenRenderbuffers(1,&depth);
            glGenTextures(1,&reflectionColor);
        }
        glBindFramebuffer(GL_FRAMEBUFFER,framebuffer);
        if (w!=targetWidth || h!=targetHeight || floatingPoint!=hdr) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,reflectionColor);
            glTexImage2D(GL_TEXTURE_2D,0,hdr?GL_RGBA16F:GL_RGB8,w,h,0,GL_RGB,GL_UNSIGNED_BYTE,NULL);
            floatingPoint=hdr;
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,reflectionColor,0);
            glBindRenderbuffer(GL_RENDERBUFFER,depth);
            glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH_COMPONENT24,w,h);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE) {
                glBindFramebuffer(GL_FRAMEBUFFER,0);
                return false;
            }
            targetWidth=w; targetHeight=h;
        }
        glViewport(0,0,w,h);
        return true;
    }
};
