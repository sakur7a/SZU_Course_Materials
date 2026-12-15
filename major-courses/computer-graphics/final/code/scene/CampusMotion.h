#pragma once
// 校巴和天鹅的轨迹，以及餐厅双扇门的局部变换。
struct ShuttlePose {
    glm::vec3 position;
    glm::vec2 tangent;
    float yaw, pitch, roll;
};

// 按地图道路中心线计算演示路线；右侧车道偏移和车辆坡度均为近似。
class ShuttleRoute {
    std::vector<glm::vec2> points;
    std::vector<float> distances;
    glm::vec2 center(float distance) const {
        float d=glm::clamp(distance,0.0f,length());
        for (size_t i=1;i<points.size();++i) {
            if (d<=distances[i]) {
                float t=(d-distances[i-1])/(distances[i]-distances[i-1]);
                return glm::mix(points[i-1],points[i],t);
            }
        }
        return points.back();
    }
    glm::vec2 lane(float distance) const {
        float d=glm::clamp(distance,0.0f,length());
        glm::vec2 p=center(d);
        glm::vec2 before=center(d-1.5f), after=center(d+1.5f);
        glm::vec2 direction=glm::normalize(after-before);
        return p+glm::vec2(-direction.y,direction.x)*1.2f;
    }
public:
    ShuttleRoute() {
        campus::Input file("assets/campus-shuttle-route.bin",std::ios::binary);
        char magic[4]={0,0,0,0}; std::uint32_t count=0;
        file.read(magic,4); file.read(reinterpret_cast<char*>(&count),4);
        if (!file || magic[0]!='S' || magic[1]!='Z' || magic[2]!='R' || magic[3]!='1' || count<2 || count>10000)
            throw std::runtime_error("Invalid campus shuttle route");
        for (std::uint32_t i=0;i<count;++i) {
            float x=0,z=0;
            file.read(reinterpret_cast<char*>(&x),4); file.read(reinterpret_cast<char*>(&z),4);
            if (!file || !std::isfinite(x) || !std::isfinite(z)) throw std::runtime_error("Truncated campus shuttle route");
            glm::vec2 p(x,z);
            float step=points.empty() ? 0.0f : glm::length(p-points.back());
            if (!points.empty() && step<.01f) throw std::runtime_error("Duplicate campus shuttle route point");
            points.push_back(p);
            distances.push_back(distances.empty() ? 0.0f : distances.back()+step);
        }
    }
    float length() const { return distances.back(); }
    ShuttlePose pose(float distance, const TerrainHeights& heights) const {
        glm::vec2 p=lane(distance), a=lane(distance-1.5f), b=lane(distance+1.5f);
        glm::vec2 direction=glm::normalize(b-a);
        glm::vec2 right(-direction.y,direction.x);
        float wheel[2][2];
        for (int i=0;i<2;++i) for (int j=0;j<2;++j) {
            glm::vec2 contact=p+direction*((i ? 1.0f : -1.0f)*1.61f)+right*((j ? 1.0f : -1.0f)*.83f);
            wheel[i][j]=heights.at(contact.x,contact.y);
        }
        // 四个接地点拟合车身平面；坡地上的车头和两侧随路面倾斜。
        float level=(wheel[0][0]+wheel[0][1]+wheel[1][0]+wheel[1][1])*.25f;
        float longitudinal=(wheel[1][0]+wheel[1][1]-wheel[0][0]-wheel[0][1])/(4*1.61f);
        float cross=(wheel[0][1]+wheel[1][1]-wheel[0][0]-wheel[1][0])/(4*.83f);
        float pitch=std::atan(longitudinal);
        ShuttlePose result={{p.x,level+.035f,p.y},direction,
                            -glm::degrees(std::atan2(direction.y,direction.x)),
                            glm::degrees(pitch),-glm::degrees(std::atan(cross/std::cos(pitch)))};
        return result;
    }
};

struct SwanPose {
    glm::vec3 position;
    glm::vec2 tangent;
    float yaw;
};

// 活动轨迹由湖区资源生成时约束在水域内部；不声称为真实动物的固定路线。
class SwanRoute {
    float centerX,centerZ,radiusX,radiusZ,level,speed,phases[5];
public:
    SwanRoute() : centerX(0),centerZ(0),radiusX(0),radiusZ(0),level(0),speed(0),phases{} {
        campus::Input file("assets/campus-wenshan-swan-route.bin",std::ios::binary);
        char magic[4]={0,0,0,0}; float values[11]={};
        file.read(magic,4); file.read(reinterpret_cast<char*>(values),sizeof(values));
        if (!file || magic[0]!='S' || magic[1]!='W' || magic[2]!='N' || magic[3]!='1')
            throw std::runtime_error("Invalid Wenshan swan route");
        for (float v:values) if (!std::isfinite(v)) throw std::runtime_error("Invalid Wenshan swan route value");
        centerX=values[0]; centerZ=values[1]; radiusX=values[2]; radiusZ=values[3]; level=values[4]; speed=values[5];
        for (int i=0;i<5;++i) phases[i]=values[6+i];
        if (radiusX<=2 || radiusZ<=2 || speed<=0 || speed>=.2f) throw std::runtime_error("Invalid Wenshan swan route size");
    }
    SwanPose pose(float elapsed,int index) const {
        float a=std::fmod(elapsed*speed+phases[index],2.0f*PI);
        glm::vec2 tangent=glm::normalize(glm::vec2(-radiusX*std::sin(a),radiusZ*std::cos(a)));
        const float spread[5]={0.0f,-.22f,.28f,-.18f,0.0f};
        glm::vec2 across(-tangent.y,tangent.x);
        SwanPose result={{centerX+radiusX*std::cos(a)+spread[index]*across.x,level,
                          centerZ+radiusZ*std::sin(a)+spread[index]*across.y},tangent,
                         -glm::degrees(std::atan2(tangent.y,tangent.x))};
        return result;
    }
};

// 两扇入口门共享网格；铰链坐标与墙的朝向由独立模型一起导出。
class KaifengEntry {
    glm::vec2 left,right,tangent;
    float floorY;
public:
    KaifengEntry() : left(0),right(0),tangent(1,0),floorY(0) {
        campus::Input file("assets/campus-kaifeng-entry.bin",std::ios::binary);
        char magic[4]={0,0,0,0}; float value[7]={};
        file.read(magic,4); file.read(reinterpret_cast<char*>(value),sizeof(value));
        if (!file || magic[0]!='K' || magic[1]!='F' || magic[2]!='E' || magic[3]!='1')
            throw std::runtime_error("Invalid Kai Feng entrance resource");
        for (float v:value) if (!std::isfinite(v)) throw std::runtime_error("Invalid Kai Feng entrance value");
        left=glm::vec2(value[0],value[1]); right=glm::vec2(value[2],value[3]);
        tangent=glm::vec2(value[4],value[5]); floorY=value[6];
        if (std::abs(glm::length(tangent)-1.0f)>.01f || glm::length(right-left)<2.0f)
            throw std::runtime_error("Invalid Kai Feng door dimensions");
    }
    glm::mat4 leaf(const glm::mat4& root, bool rightSide, float opening) const {
        glm::vec2 hinge=rightSide ? right : left;
        glm::mat4 basis(1.0f);
        basis[0]=glm::vec4(tangent.x,0,tangent.y,0);
        basis[1]=glm::vec4(0,1,0,0);
        basis[2]=glm::vec4(-tangent.y,0,tangent.x,0);
        basis[3]=glm::vec4(hinge.x,floorY,hinge.y,1);
        return glm::rotate(root*basis,glm::radians(rightSide ? 180.0f+75.0f*opening : -75.0f*opening),glm::vec3(0,1,0));
    }
};
