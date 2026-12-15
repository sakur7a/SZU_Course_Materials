#pragma once
// 文山湖南岸。背景是低层次的可投影远景外壳，不包含校外道路或室内空间。
// 湖岸网格使用当前校内地形。同一相机只更改初始位置与镜头，仍然可以自由漫游。
namespace wenshan {
const std::string directory="assets/modeling/wenshan-evening/";
const float waterLevel=9.12578125f;
inline std::vector<Vertex> mesh(const char* name){
    return readMesh(directory+name+".mesh",true);
}
struct Lamps {
    std::vector<glm::vec4> lights,posts,trees;
    Lamps(){
        campus::Input stream(directory+"shore.tsv");
        if(!stream)throw std::runtime_error("Missing Wenshan shore index");
        char k;glm::vec4 p;
        while(stream>>k){
            if(!(stream>>p.x>>p.y>>p.z>>p.w) || !std::isfinite(p.x+p.y+p.z+p.w) ||
               p.x< -476.f || p.x> -169.f || p.z<105.f || p.z>315.f || p.w<=.0f || p.w>16.f)
                throw std::runtime_error("Invalid Wenshan fixture");
            if(k=='L')lights.push_back(p);
            else if(k=='B')posts.push_back(p);
            else if(k=='T')trees.push_back(p);
            else throw std::runtime_error("Unknown Wenshan fixture type");
        }
    }
};
inline const Lamps& sites(){static const Lamps data;return data;}
inline float atmosphere(glm::vec3 eye){
    // 本地曝光随观察位置平滑过渡。切换视角时，校园其他区域保持自己的夜景。
    glm::vec2 d=(glm::vec2(eye.x,eye.z)-glm::vec2(-315.f,204.f))/glm::vec2(149.f,99.f);
    return (1.f-glm::smoothstep(.83f,1.34f,glm::length(d)))*
           (1.f-glm::smoothstep(19.f,55.f,eye.y));
}
struct Vista {
    Mesh apartments{mesh("apartments")},glazing{mesh("glazing")};
    Mesh posts{mesh("posts")},bulbs{mesh("bulbs")};
    Mesh trunks{mesh("trunks")},leaves{mesh("leaves")},twigs{mesh("twigs")},reeds{mesh("reeds")};
    // 多盏岸灯投影到树下草地。红、绿通道分别为无遮挡照度和树干遮挡后的照度。
    GLuint grassLight=loadRgbaTexture(directory+"lawn.rgba");
    ~Vista(){glDeleteTextures(1,&grassLight);}
    float exposure=0;
    bool detailed=false;
};
} // namespace wenshan
