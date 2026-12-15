#pragma once
// 校园地图以左上角为原点。UI 单位与 GLFW 逻辑窗口坐标、实际帧缓冲像素分开处理。
namespace nav {
using glm::vec2;
using glm::vec3;
using glm::vec4;
struct Rect {
    float x,y,w,h;
    Rect(float left=0,float top=0,float width=0,float height=0):x(left),y(top),w(width),h(height){}
    bool has(vec2 p) const {return p.x>=x && p.y>=y && p.x<x+w && p.y<y+h;}
    bool touches(Rect b,float gap=0) const {
        return x<b.x+b.w+gap && b.x<x+w+gap && y<b.y+b.h+gap && b.y<y+h+gap;
    }
    Rect pad(float d) const {return {x-d,y-d,w+2*d,h+2*d};}
    vec2 center() const {return {x+w*.5f,y+h*.5f};}
};

inline vec4 rgb(unsigned n,float a=1) {
    return vec4((n>>16)&255,(n>>8)&255,n&255,255)/255.f*vec4(1,1,1,a);
}
inline unsigned nextChar(const std::string& s,size_t& i) {
    unsigned a=(unsigned char)s[i++];
    if (a<128) return a;
    int count=a<224?1:a<240?2:3;
    a&=0x7f>>(count+1);
    while(count-- && i<s.size()) a=(a<<6)|((unsigned char)s[i++]&63);
    return a;
}
inline std::string utf8(unsigned ch) {
    std::string s;
    if(ch<128) s+=char(ch);
    else if(ch<2048){s+=char(192|(ch>>6));s+=char(128|(ch&63));}
    else if(ch<=65535) {s+=char(224|(ch>>12));s+=char(128|((ch>>6)&63));s+=char(128|(ch&63));}
    return s;
}
struct Glyph {float x,y,advance;};

class Canvas {
    struct V {vec2 p,uv;vec4 color;vec3 bounds;};
    struct Batch {GLuint texture;GLsizei start,count;Rect clip;};
    std::vector<V> vertices;
    std::vector<Batch> batches;
    std::map<unsigned,Glyph> glyphs;
    Rect clip;
    int fbW=0,fbH=0;
    GLuint program=0,vao=0,vbo=0;
    void setup(){
        program=loadShaderProgram("shaders/navigation.vert.glsl","shaders/navigation.frag.glsl");
        glGenVertexArrays(1,&vao);glBindVertexArray(vao);
        glGenBuffers(1,&vbo);glBindBuffer(GL_ARRAY_BUFFER,vbo);
        auto attribute=[](unsigned id,int n,size_t offset){
            glEnableVertexAttribArray(id);
            glVertexAttribPointer(id,n,GL_FLOAT,GL_FALSE,sizeof(V),reinterpret_cast<const void*>(offset));
        };
        attribute(0,2,offsetof(V,p));attribute(1,2,offsetof(V,uv));
        attribute(2,4,offsetof(V,color));attribute(3,3,offsetof(V,bounds));
        glBindVertexArray(0);
        glActiveTexture(GL_TEXTURE0);
        font=loadRgbaTexture("assets/navigation/glyphs.rgba");
        // 界面字体取稍精细一级的 mip，避免细笔画在高密度屏幕上糊成一片。
        glTexParameterf(GL_TEXTURE_2D,GL_TEXTURE_LOD_BIAS,-.55f);
        icons=loadRgbaTexture("assets/navigation/icons.rgba");
    }
    void emit(const V& a,const V& b,const V& c,const V& d,GLuint tex) {
        if(batches.empty() || batches.back().texture!=tex ||
           batches.back().clip.x!=clip.x || batches.back().clip.y!=clip.y ||
           batches.back().clip.w!=clip.w || batches.back().clip.h!=clip.h)
            batches.push_back({tex,GLsizei(vertices.size()),0,clip});
        vertices.insert(vertices.end(),{a,b,c,a,c,d});
        batches.back().count+=6;
    }
public:
    float width=1280,height=800;
    GLuint font=0,icons=0,heading=0,base=0,guide=0,gallery=0,coverPhoto=0;
    float galleryRows=7;
    Canvas(){
        campus::Input f("assets/navigation/glyphs.tsv");
        unsigned cp,b;Glyph g;
        while(f>>cp>>b>>g.x>>g.y>>g.advance)glyphs[cp+b*65536]=g;
        if(!glyphs.count('?') || !glyphs.count('?' +65536))throw std::runtime_error("Missing navigation font");
    }
    ~Canvas(){
        if (!program) return;
        const GLuint tex[]={font,icons,heading,base,guide,gallery,coverPhoto};
        glDeleteTextures(7,tex);glDeleteBuffers(1,&vbo);glDeleteVertexArrays(1,&vao);glDeleteProgram(program);
    }
    Canvas(const Canvas&)=delete;
    Canvas& operator=(const Canvas&)=delete;
    // 全图与罗盘共用一张底图。直接从机位启动时也只在首次显示后上传。
    GLuint campusTexture(){
        if(!base)base=loadRgbaTexture("assets/navigation/campus.rgba");
        return base;
    }
    void start(int pixelW,int pixelH,bool opened,bool reference){
        if(!program)setup();
        glActiveTexture(GL_TEXTURE0);
        if(opened&&!heading)heading=loadRgbaTexture("assets/navigation/heading.rgba");
        if(opened&&!reference)campusTexture();
        if(opened&&reference&&!guide)guide=loadTexture("assets/navigation/guide-2023.ppm");
        fbW=pixelW;fbH=pixelH;
        vertices.clear();batches.clear();unclip();
    }
    void finish(){
        if(vertices.empty())return;
        glDisable(GL_DEPTH_TEST);glDepthMask(GL_FALSE);glDisable(GL_CULL_FACE);
        glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(program);glBindVertexArray(vao);
        glUniform2f(glGetUniformLocation(program,"screen"),width,height);
        glUniform1i(glGetUniformLocation(program,"atlas"),0);
        glBindBuffer(GL_ARRAY_BUFFER,vbo);
        glBufferData(GL_ARRAY_BUFFER,vertices.size()*sizeof(V),vertices.data(),GL_STREAM_DRAW);
        glEnable(GL_SCISSOR_TEST);
        for(const Batch& b:batches) {
            const Rect& r=b.clip;
            glScissor(int(std::round(r.x*fbW/width)),int(std::round((height-r.y-r.h)*fbH/height)),
                      int(std::round(r.w*fbW/width)),int(std::round(r.h*fbH/height)));
            glBindTexture(GL_TEXTURE_2D,b.texture?b.texture:font);
            glDrawArrays(GL_TRIANGLES,b.start,b.count);
        }
        glDisable(GL_SCISSOR_TEST);glDisable(GL_BLEND);glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_TEST);glBindVertexArray(0);
    }
    void setClip(Rect r){clip=r;}
    void panel(Rect r,float mode,vec4 data,GLuint texture=0){
        if(!clip.touches(r))return;
        vec3 sh(r.w,r.h,mode);
        emit({{r.x,r.y},{0,0},data,sh},{{r.x+r.w,r.y},{1,0},data,sh},
             {{r.x+r.w,r.y+r.h},{1,1},data,sh},{{r.x,r.y+r.h},{0,1},data,sh},texture);
    }
    // 一张 7 列的实景图集复用于列表、封面和载入页，按宽高比居中裁剪。
    void photograph(Rect r,int id,float radius,bool cover=false,float brightness=1.f){
        if(cover){
            if(!coverPhoto)coverPhoto=loadTexture("assets/navigation/cover.ppm");
            panel(r,-6,{0,radius,1,brightness},coverPhoto);
            return;
        }
        if(!gallery){
            glActiveTexture(GL_TEXTURE0);
            gallery=loadTexture("assets/navigation/gallery.ppm");
            glTexParameterf(GL_TEXTURE_2D,GL_TEXTURE_LOD_BIAS,-.45f);
        }
        panel(r,-5.f,{float(id),radius,galleryRows,brightness},gallery);
    }
    void plate(Rect r,float radius=14.f,float opacity=.95f){
        shadow(r,radius);
        box(r,rgb(0xf4dab0,.50f),radius);
        box(r.pad(-1.f),rgb(0x24222d,opacity),radius-1.f);
    }
    void hint(vec2 at,const std::string& msg,bool top=false){
        float w=measure(msg,13,true)+26;
        float x=glm::clamp(at.x-w*.5f,12.f,width-w-12.f),y=at.y+(top?-39.f:10.f);
        box({x,y,w,29},rgb(0x201e28,.96f),9);
        center(msg,{x+.5f*w,y+14.5f},13,rgb(0xfff3db),true);
    }
    void unclip(){clip=Rect(0,0,width,height);}
    void box(Rect r,vec4 color,float radius=0,GLuint tex=0,Rect uv=Rect(0,0,1,1)){
        if(!clip.touches(r)||r.w<=0||r.h<=0)return;
        vec3 sh(r.w,r.h,tex?-1:radius);
        emit({{r.x,r.y},{uv.x,uv.y},color,sh},{{r.x+r.w,r.y},{uv.x+uv.w,uv.y},color,sh},
             {{r.x+r.w,r.y+r.h},{uv.x+uv.w,uv.y+uv.h},color,sh},{{r.x,r.y+r.h},{uv.x,uv.y+uv.h},color,sh},tex);
    }
    // 罗盘的局部坐标用 [-1,1]，其余参数放在四个角共享的属性中。
    // 不切换着色器，和原先的字体、图标一起提交。
    void dialQuad(vec2 c,float radius,vec3 mode,vec4 params,GLuint texture=0){
        vec2 u(radius,0),v(0,radius);
        emit({c-u-v,{-1,-1},params,mode},{c+u-v,{1,-1},params,mode},
             {c+u+v,{1,1},params,mode},{c-u+v,{-1,1},params,mode},texture);
    }
    void shadow(Rect r,float radius){
        box({r.x-2,r.y-1,r.w+4,r.h+6},rgb(0x31202a,.055f),radius+2);
        box({r.x-1,r.y,r.w+2,r.h+3},rgb(0x31202a,.10f),radius+1);
    }
    void line(vec2 a,vec2 b,float thickness,vec4 color){
        vec2 axis=b-a;
        if(glm::length(axis)<.01f)return;
        vec2 q=glm::normalize(vec2(-axis.y,axis.x))*(thickness*.5f);
        vec3 sh(0.f);
        emit({a+q,{0,0},color,sh},{b+q,{1,0},color,sh},{b-q,{1,1},color,sh},{a-q,{0,1},color,sh},0);
    }
    void circle(vec2 p,float r,vec4 color){box({p.x-r,p.y-r,2*r,2*r},color,r);}
    void icon(int id,vec2 p,float size,vec4 color){
        box({p.x-size/2,p.y-size/2,size,size},color,0,icons,
            {(id%8)/8.f,(id/8)/6.f,1.f/8,1.f/6});
    }
    const Glyph& glyph(unsigned cp,bool bold) const {
        unsigned k=bold?65536:0;
        auto it=glyphs.find(k+cp);
        return it==glyphs.end()?glyphs.at(k+'?'):it->second;
    }
    float measure(const std::string& s,float size,bool bold=false) const {
        float total=0;
        for(size_t i=0;i<s.size();)total+=glyph(nextChar(s,i),bold).advance;
        return total*(size/40);
    }
    void text(const std::string& s,float x,float cy,float sz,vec4 color,bool bold=false,float maxW=1e6f){
        float start=x;
        for(size_t i=0;i<s.size();){
            unsigned ch=nextChar(s,i);
            const Glyph& g=glyph(ch,bold);
            const float w=g.advance*sz/40;
            if(x-start+w+(i<s.size()?sz:0)>maxW){
                if(x+sz<=start+maxW)text(u8"…",x,cy,sz,color,bold);
                break;
            }
            if(ch!=' ')box({x+w*.5f-sz*.7f,cy-sz*.70f,sz*1.4f,sz*1.4f},color,0,font,
                            {g.x/2048,g.y/2048,56.f/2048,56.f/2048});
            x+=w;
        }
    }
    void center(const std::string& s,vec2 p,float sz,vec4 color,bool bold=false){
        text(s,p.x-measure(s,sz,bold)*.5f,p.y,sz,color,bold);
    }
};
} // namespace nav
