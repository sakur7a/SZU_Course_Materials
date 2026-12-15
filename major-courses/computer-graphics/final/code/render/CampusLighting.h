#pragma once
// 纹理数组使用相同的层宽和 mip 级数。RGB 保存可见颜色，A 保存微表面高度。
namespace campusLight {
const int materialCount=8;
const char* const materialNames[materialCount]={"satin-bronze","black-granite","silver-stone","ivory-panels",
                                               "mineral-render","brick","teak","pool-tile"};
inline std::vector<unsigned char> mapData(const char* name){
    const std::string path=std::string("assets/finishes/")+name+".rgba";
    campus::Input file(path,std::ios::binary);
    std::uint32_t w=0,h=0;
    file.read(reinterpret_cast<char*>(&w),4);file.read(reinterpret_cast<char*>(&h),4);
    if(w!=512 || h!=512)throw std::runtime_error("Invalid material size: "+path);
    std::vector<unsigned char> bytes(w*h*4);
    file.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(bytes.size()));
    if(!file || file.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Invalid material data: "+path);
    return bytes;
}
inline GLuint createMaps(){
    GLuint texture=0;
    glGenTextures(1,&texture);glBindTexture(GL_TEXTURE_2D_ARRAY,texture);
    glTexImage3D(GL_TEXTURE_2D_ARRAY,0,GL_RGBA8,512,512,materialCount,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
    for(int layer=0;layer<materialCount;++layer){
        auto bytes=mapData(materialNames[layer]);
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY,0,0,0,layer,512,512,1,GL_RGBA,GL_UNSIGNED_BYTE,bytes.data());
    }
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    if(glfwExtensionSupported("GL_EXT_texture_filter_anisotropic")){
        GLfloat limit=1;glGetFloatv(0x84FF,&limit);
        glTexParameterf(GL_TEXTURE_2D_ARRAY,0x84FE,std::min(limit,8.f));
    }
    return texture;
}

// 校园的美术用光照时间表。每个时刻共享同一个混合系数，避免天空仍亮着而水面已入夜。
// 13:00、18:00、21:00 保留原来的日间、夕照和文山湖夜景参数。
struct Sun {
    struct Key {
        float time;
        glm::vec3 direction,direct,sky,horizon,zenith;
        float lamps,warm,night;
    };
    glm::vec3 direction,direct,sky,horizon,zenith;
    float lamps,warm,night;

    explicit Sun(int mode):Sun(CampusClock::presetHour(mode)){}
    explicit Sun(float hour) {
        static const Key schedule[]={
            {0.f,{.13f,.88f,-.64f},{.068f,.101f,.159f},{.123f,.168f,.267f},{.121f,.176f,.29f},{.009f,.022f,.082f},.90f,0,1},
            {4.15f,{-.39f,.47f,-.64f},{.104f,.143f,.211f},{.146f,.194f,.295f},{.224f,.259f,.416f},{.040f,.067f,.191f},.96f,0,1},
            {5.66f,{.71f,.32f,.02f},{.413f,.290f,.276f},{.338f,.346f,.470f},{.952f,.596f,.513f},{.209f,.231f,.44f},.68f,.52f,.45f},
            {6.5f,{.93f,.30f,.23f},{.991f,.705f,.516f},{.414f,.459f,.538f},{1.f,.818f,.638f},{.369f,.504f,.681f},.17f,.84f,0},
            {9.f,{.73f,.81f,.58f},{.825f,.742f,.615f},{.461f,.519f,.584f},{.862f,.909f,.966f},{.249f,.548f,.831f},0,0,0},
            {11.8f,{.002f,1.f,.57f},{.765f,.712f,.624f},{.467f,.513f,.571f},{.819f,.881f,.923f},{.191f,.463f,.788f},0,0,0},
            {13.f,{-.40f,1.f,.68f},{.723f,.671f,.575f},{.446f,.501f,.565f},{.829f,.885f,.915f},{.196f,.474f,.784f},0,0,0},
            {16.f,{-.94f,.65f,.10f},{.91f,.736f,.51f},{.436f,.485f,.542f},{.958f,.848f,.733f},{.201f,.432f,.700f},.035f,.23f,0},
            {18.f,{-.82f,.31f,-.42f},{1.01f,.655f,.367f},{.405f,.405f,.48f},{1.f,.711f,.492f},{.223f,.345f,.535f},.49f,1,0},
            {18.75f,{-.91f,.15f,-.47f},{.71f,.344f,.242f},{.355f,.33f,.459f},{.974f,.530f,.452f},{.199f,.201f,.424f},.81f,.81f,.19f},
            {19.5f,{-.27f,.35f,-.75f},{.155f,.177f,.29f},{.230f,.261f,.394f},{.43f,.389f,.574f},{.063f,.117f,.278f},.97f,.12f,.87f},
            {21.f,{.55f,.65f,-.77f},{.112f,.16f,.236f},{.165f,.213f,.317f},{.174f,.279f,.42f},{.019f,.043f,.141f},1,0,1},
            {24.f,{.13f,.88f,-.64f},{.068f,.101f,.159f},{.123f,.168f,.267f},{.121f,.176f,.29f},{.009f,.022f,.082f},.90f,0,1}
        };
        const float h=CampusClock::wrap(hour);
        size_t i=1;
        while(schedule[i].time<=h && i+1<sizeof(schedule)/sizeof(Key))++i;
        const Key& a=schedule[i-1];
        const Key& b=schedule[i];
        const float t=glm::smoothstep(a.time,b.time,h);
        direction=glm::normalize(glm::mix(a.direction,b.direction,t));
        direct=glm::mix(a.direct,b.direct,t);
        sky=glm::mix(a.sky,b.sky,t);
        horizon=glm::mix(a.horizon,b.horizon,t);
        zenith=glm::mix(a.zenith,b.zenith,t);
        lamps=glm::mix(a.lamps,b.lamps,t);
        warm=glm::mix(a.warm,b.warm,t);
        night=glm::mix(a.night,b.night,t);
    }
    void bind(GLuint program)const{
        auto put=[&](const char* name,const glm::vec3& p){
            glUniform3fv(glGetUniformLocation(program,name),1,glm::value_ptr(p));
        };
        put("lightDirection",direction);put("directTint",direct);put("skyIrradiance",sky);
        put("horizonTint",horizon);put("zenithTint",zenith);
        glUniform1f(glGetUniformLocation(program,"lampPower"),lamps);
        glUniform2f(glGetUniformLocation(program,"skyMix"),warm,night);
    }
};

// 校内照明示意布置。避开车道、连桥、既有步道轴线，柱脚直接取当前三角面高度。
// w 为灯具高度，矮灯沿展台与绿地外缘，柱灯照亮主路和北馆的前场。
struct SiteFixtures {
    std::vector<glm::vec4> all;
    std::array<glm::vec4,7> bank;
};
inline const SiteFixtures& fixtures(){
    static const auto sites=[](){
        TerrainHeights h;
        SiteFixtures output;
        auto& result=output.all;
        auto add=[&](float x,float z,float height,float base=0.f){
            result.emplace_back(x,h.at(x,z)+base,z,height);
        };
        for(int j=0;j<10;++j){
            float z=-665.f+26*j;
            float x=286.f+(z+688)*.019f;
            if(j!=8)add(x-8.55f,z,4.85f);
            if(j!=6)add(x+10.52f,z,4.85f);
        }
        // 图书馆前场的铺面比地形高 55 mm。
        add(-130.83f,-39.9f,3.72f);add(-95.49f,-46.77f,3.72f);
        add(-132.93f,-50.69f,3.72f,.055f);add(-97.59f,-57.56f,3.72f,.055f);
        add(-124.64f,-60.46f,.82f,.055f);add(-108.93f,-63.51f,.82f,.055f);
        add(-122.16f,-47.69f,.82f,.055f);add(-106.45f,-50.75f,.82f,.055f);
        for(glm::vec2 p:{glm::vec2(-377,174),{-393,178},{-402,189},{-411,180},{-221,205},{-220,219}})
            add(p.x,p.y,3.4f);
        for(glm::vec2 p:{glm::vec2(-103,26),{-109,45},{-100,25},{-93,31}})
            add(p.x,p.y,.78f);
        // 西岸弧形花池顶部，六棵棕榈之间布灯，不在亲水台阶上立杆。
        for(int i=-3;i<=3;++i){
            auto d=tianren::radial(std::atan2(.69f,.72f)+glm::radians(i*22.8f));
            output.bank[i+3]={-377+8.16f*d.x,h.at(-377,190)+1.27f,190+8.16f*d.z,.81f};
            result.push_back(output.bank[i+3]);
        }
        return output;
    }();
    return sites;
}
inline const std::vector<glm::vec4>& siteLamps(){return fixtures().all;}
inline std::vector<Vertex> lampGeometry(bool diffuser){
    std::vector<Vertex> v;
    for(const auto& p:siteLamps()){
        glm::vec3 foot(p);
        bool tall=p.w>2;
        float h=p.w;
        auto part=[&](float y,float z,float r0,float r1){
            for(int i=0;i<16;++i){
                glm::vec3 a=tianren::radial(2*PI*i/16),b=tianren::radial(2*PI*(i+1)/16);
                glm::vec3 n=glm::normalize(a+b+glm::vec3(0,2*(r0-r1)/(z-y),0));
                glm::vec3 lo=foot+glm::vec3(0,y,0),hi=foot+glm::vec3(0,z,0);
                quad(v,lo+a*r0,lo+b*r0,hi+b*r1,hi+a*r1,n);
            }
        };
        if(diffuser){
            part(h-.32f,h-.08f,tall?.104f:.076f,tall?.35f:.077f);
        }else{
            part(-.13f,.105f,.147f,.147f);
            part(.105f,.18f,.147f,.088f);
            part(.18f,h-.33f,.086f,tall?.052f:.082f);
            part(h-.33f,h-.31f,.097f,tall?.115f:.09f);
            part(h-.08f,h-.04f,tall?.366f:.091f,tall?.369f:.091f);
            part(h-.04f,h,tall?.369f:.091f,0.001f);
        }
    }
    return v;
}

// 只在加载时读取已有路灯模型和矮灯灯罩。按灯光半径写入相交的空间格子，
// 着色器只需访问当前片元所在的格子，灯位随坡面修正结果落位。
struct Lamps {
    static constexpr int cells=160;
    static constexpr float cell=12.f;
    std::vector<glm::vec4> sources;
    std::vector<glm::vec4> table;
    void add(glm::vec3 p,float reach){
        for(const auto& q:sources)if(glm::distance(p,glm::vec3(q))<.55f)return;
        sources.emplace_back(p,reach);
    }
    void centers(const std::vector<Vertex>& v,size_t group,float radius){
        if(v.size()%group)throw std::runtime_error("Invalid lamp mesh");
        for(size_t i=0;i<v.size();i+=group){
            glm::vec3 low=v[i].p,high=low;
            for(size_t j=i+1;j<i+group;++j){
                low=glm::min(low,v[j].p);high=glm::max(high,v[j].p);
            }
            add((low+high)*.5f,radius);
        }
    }
    Lamps():table(cells*cells,glm::vec4(0)){
        centers(fitRoadFixtures(huicuiMesh("campus-network-lamp-heads.mesh","assets/campus-network-lamp-heads.mesh"),48),48,13.2f);
        centers(readMesh("assets/modeling/landscape/diffusers.mesh"),30,4.1f);
        // 街道附加层每盏灯有 14 个灯罩面。排除标牌的白底圆片。
        auto reflectors=readMesh("assets/modeling/interior-roads/reflector.mesh");
        for(size_t i=0;i+84<=reflectors.size();i+=84){
            glm::vec3 a=reflectors[i].p,b=reflectors[i+42].p;
            if(std::abs(a.y-b.y)<.002f && std::abs(glm::distance(a,b)-.612f)<.004f)
                add(.5f*(a+b)-glm::vec3(0,.09f,0),13.2f);
        }
        for(const auto& p:siteLamps())
            add(glm::vec3(p)-glm::vec3(0,.22f-p.w,0),p.w>2?15.5f:4.9f);
        // 北馆入口顶板下的嵌灯按柱廊布置，朝地面递减。
        for(float x:{-19.f,-10.5f,-2.f,6.5f,15.f,23.5f}){
            const float a=glm::radians(11.f);
            add({-126.4f+std::cos(a)*x+std::sin(a)*27.f,33.81f,-102.9f-std::sin(a)*x+std::cos(a)*27.f},10.2f);
        }
        // 南馆雨棚底高来自 huizhi 资产的本地 y=3.82 m，按入口轴线布置嵌灯。
        for(float x:{-30.f,-25.f,-19.f,-13.f}){
            const float a=glm::radians(11.f);
            add({-62.4f+std::cos(a)*x-std::sin(a)*23.58f,25.6f,128.1f-std::sin(a)*x-std::cos(a)*23.58f},10.5f);
        }
        for(const auto& p:streets::sites().lights)add(glm::vec3(p),p.w);
        for(const auto& p:wenshan::sites().lights)add(glm::vec3(p),p.w);
        for(const auto& p:zhili::sites().lights)add(glm::vec3(p),p.w);
        std::vector<std::vector<glm::vec4>> buckets(cells*cells);
        for(const auto& p:sources){
            int cx=int(std::floor(p.x/cell))+cells/2,cz=int(std::floor(p.z/cell))+cells/2;
            for(int j=cz-2;j<=cz+2;++j)for(int i=cx-2;i<=cx+2;++i){
                if(i<0||j<0||j>=cells||i>=cells)continue;
                float dx=std::max(0.f,std::abs((i+.5f-cells/2)*cell-p.x)-cell*.5f);
                float dz=std::max(0.f,std::abs((j+.5f-cells/2)*cell-p.z)-cell*.5f);
                if(dx*dx+dz*dz>=p.w*p.w)continue;
                buckets[j*cells+i].push_back(p);
            }
        }
        // 前 cells 行保存每格的起始位置与数量，剩余区域连续存灯位和半径。
        // 商铺密集处可以容纳多盏檐灯，空地无需预留整排灯位。
        for(size_t k=0;k<buckets.size();++k){
            table[k]=glm::vec4(float(table.size()),float(buckets[k].size()),0,0);
            table.insert(table.end(),buckets[k].begin(),buckets[k].end());
        }
        table.resize((table.size()+cells-1)/cells*cells,glm::vec4(0));
    }
    GLuint upload()const{
        GLuint tex=0;glGenTextures(1,&tex);glBindTexture(GL_TEXTURE_2D,tex);
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA32F,cells,GLsizei(table.size()/cells),0,GL_RGBA,GL_FLOAT,table.data());
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        return tex;
    }
};
} // namespace campusLight
