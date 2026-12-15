#pragma once
// 入口雨棚、致理楼中庭和两者之间的校道共用同一套坐标。图层只提供几何和灯源，
// 阴影仍由全校的深度绘制通道生成，人物碰撞和可行走面另行登记。
namespace zhili {
const std::string directory="assets/modeling/zhili-evening/";
struct Sites {
    std::vector<glm::vec4> lights,posts,trees;
    Sites(){
        campus::Input stream(directory+"sites.tsv");
        char type;
        glm::vec4 p;
        while(stream>>type){
            if(!(stream>>p.x>>p.y>>p.z>>p.w) || !std::isfinite(p.x+p.y+p.z+p.w) ||
               (type!='L' && type!='B' && type!='T') || p.x<105 || p.x>465 || p.z<280 || p.z>589 ||
               p.w<=0 || p.w>16)throw std::runtime_error("Invalid south district site");
            (type=='L'?lights:type=='T'?trees:posts).push_back(p);
        }
        if(lights.empty() || posts.empty())throw std::runtime_error("Incomplete Zhili light and planting data");
    }
};
inline const Sites& sites(){static const Sites data;return data;}

// 校园局部的暖色散射按相机位置渐变，任意漫游镜头都可看到相同的建筑和照明。
inline float atmosphere(glm::vec3 eye){
    const glm::vec2 q=glm::abs(glm::vec2(eye.x,eye.z)-glm::vec2(257,434));
    float d=glm::length(glm::max(q-glm::vec2(102,56),glm::vec2(0)));
    return (1.f-glm::smoothstep(7.f,105.f,d))*(1.f-glm::smoothstep(41.f,148.f,eye.y));
}
// 楼梯接在旧连桥第一个折点之后，原网格的栏板和顶杆在这里仍是一整跨。
// 按同一对端柱定位，只拆横跨新出口的十个三角面。端柱、桥面与底板都保留。
// 朝外侧的余段和平台回栏随楼梯一同生成，照明、投影与行走读取相同开口。
inline std::vector<Vertex> bridgeAtLanding(bool rail){
    const char* file=rail?"campus-bridge-rails.mesh":"campus-bridge.mesh";
    std::vector<Vertex> vertices=readMesh(southCampusMesh(file,huiziMesh(file,huiyuanMesh(file))));
    const glm::vec2 along=glm::normalize(glm::vec2(26.55324f,47.188548f));
    const glm::vec2 out(-along.y,along.x);
    size_t written=0;
    for(size_t i=0;i<vertices.size();i+=3){
        float first=10000.f,last=-10000.f;
        bool inBay=true;
        for(int j=0;j<3;++j){
            const glm::vec3 p=vertices[i+j].p;
            const auto d=glm::vec2(p.x,p.z)-glm::vec2(309.25324f,438.34476f);
            const float u=glm::dot(d,along),v=glm::dot(d,out);
            if(v<3.30f||v>3.92f||p.y<6.30f||p.y>8.10f){inBay=false;break;}
            first=std::min(first,u);last=std::max(last,u);
        }
        if(inBay && std::abs(first-16.36f)<.04f && std::abs(last-20.34f)<.04f)continue;
        if(written!=i)for(int k=0;k<3;++k)vertices[written+k]=vertices[i+k];
        written+=3;
    }
    if(vertices.size()-written!=(rail?24u:6u))throw std::runtime_error("Unexpected bridge at Zhili landing");
    vertices.resize(written);
    return vertices;
}
struct Part {
    std::string name;
    bool casts;
    std::unique_ptr<Mesh> mesh;
};
class District {
    std::vector<Part> parts;
public:
    District(){
        campus::Input in(directory+"layers.tsv");
        std::string name;
        unsigned count;
        while(in>>name>>count){
            auto v=readMesh(directory+name+".mesh");
            if(v.size()!=size_t(count)*3)throw std::runtime_error("Unexpected Zhili layer size");
            const bool casts=name!="lamps" && name!="road" && name!="lights";
            parts.push_back({name,casts,std::unique_ptr<Mesh>(new Mesh(campus::PreparedMesh(std::move(v))))});
        }
        if(parts.empty())throw std::runtime_error("Missing Zhili meshes");
    }
    template<class R,class Texture>
    void draw(R& r,const glm::mat4& root,Texture white)const{
        for(const auto& part:parts){
            if(r.depthPass && !part.casts)continue;
            r.draw(*part.mesh,root,white,glm::vec3(1),glm::vec2(1),SOUTH_DETAIL);
        }
    }
};
} // namespace zhili
