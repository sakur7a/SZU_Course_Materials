#pragma once
// 地形高度采样、道路接坡、弯道裁切与岸线衔接。
// 与地形网格使用同一份采样值；用于约束自由相机和放置地标。
class TerrainHeights {
public:
    struct Patch {
        std::uint32_t nx,nz;
        float x0,x1,z0,z1;
        std::vector<float> values;
        float at(float x,float z) const {
            float u=glm::clamp((x-x0)/(x1-x0),0.0f,1.0f)*(nx-1);
            float v=glm::clamp((z-z0)/(z1-z0),0.0f,1.0f)*(nz-1);
            unsigned i=std::min(static_cast<unsigned>(u),nx-2),j=std::min(static_cast<unsigned>(v),nz-2);
            float a=u-i,b=v-j,p=values[j*nx+i],q=values[j*nx+i+1];
            float r=values[(j+1)*nx+i],s=values[(j+1)*nx+i+1];
            return b>=a ? (1-b)*p+(b-a)*r+a*s : (1-a)*p+b*s+(a-b)*q;
        }
    };
    std::uint32_t nx, nz;
    float x0, x1, z0, z1;
    std::vector<float> values;
    std::vector<Patch> patches;
    explicit TerrainHeights(bool withRoadGrades=true) : nx(0), nz(0), x0(0), x1(0), z0(0), z1(0) {
        campus::Input f("assets/campus-heights.bin",std::ios::binary);
        f.read(reinterpret_cast<char*>(&nx),4); f.read(reinterpret_cast<char*>(&nz),4);
        f.read(reinterpret_cast<char*>(&x0),4); f.read(reinterpret_cast<char*>(&x1),4);
        f.read(reinterpret_cast<char*>(&z0),4); f.read(reinterpret_cast<char*>(&z1),4);
        if (!f || nx < 2 || nz < 2 || nx > 1024 || nz > 1024 || x1 <= x0 || z1 <= z0)
            throw std::runtime_error("Invalid campus terrain heights");
        values.resize(static_cast<size_t>(nx)*nz);
        f.read(reinterpret_cast<char*>(&values[0]), static_cast<std::streamsize>(values.size()*sizeof(float)));
        if (!f) throw std::runtime_error("Truncated campus terrain heights");
        // 仅更新天人广场草坪内部的网格点。原始高程不匹配时拒绝静默覆盖新版地形。
        campus::Input grades("assets/modeling/landscape/terrain.tsv");
        int x,z,gradeCount=0; float before,after;
        if (!grades) throw std::runtime_error("Missing Tianren Square grade table");
        while (grades>>x>>z>>before>>after) {
            int i=int(std::round((x-x0)*(nx-1)/(x1-x0)));
            int j=int(std::round((z-z0)*(nz-1)/(z1-z0)));
            if (i<0 || i>=int(nx) || j<0 || j>=int(nz) || x< -120 || x> -90 || z< -20 || z>60 ||
                !std::isfinite(after) || !std::isfinite(before) || x%10 || z%10 || std::abs(values[j*nx+i]-before)>.001f)
                throw std::runtime_error("Tianren Square terrain baseline changed");
            values[j*nx+i]=after; ++gradeCount;
        }
        if (!grades.eof() || gradeCount!=19) throw std::runtime_error("Invalid Tianren Square grade table");
        // 补丁与实际细分地形共用采样，贴地行走时不会穿进新路面或悬空。
        campus::Input detail("assets/campus-terrain-patches.bin",std::ios::binary);
        char magic[4]={0,0,0,0}; std::uint32_t count=0;
        detail.read(magic,4); detail.read(reinterpret_cast<char*>(&count),4);
        if (!detail || std::string(magic,4)!="SZP1" || count>16)
            throw std::runtime_error("Invalid campus terrain detail");
        for (std::uint32_t n=0;n<count;++n) {
            Patch p;
            detail.read(reinterpret_cast<char*>(&p.nx),4); detail.read(reinterpret_cast<char*>(&p.nz),4);
            detail.read(reinterpret_cast<char*>(&p.x0),4); detail.read(reinterpret_cast<char*>(&p.x1),4);
            detail.read(reinterpret_cast<char*>(&p.z0),4); detail.read(reinterpret_cast<char*>(&p.z1),4);
            if (!detail || p.nx<2 || p.nz<2 || p.nx>1024 || p.nz>1024 || p.x1<=p.x0 || p.z1<=p.z0 ||
                p.x0<x0 || p.x1>x1 || p.z0<z0 || p.z1>z1)
                throw std::runtime_error("Invalid campus terrain detail bounds");
            p.values.resize(static_cast<size_t>(p.nx)*p.nz);
            detail.read(reinterpret_cast<char*>(&p.values[0]),static_cast<std::streamsize>(p.values.size()*sizeof(float)));
            if (!detail) throw std::runtime_error("Truncated campus terrain detail");
            patches.push_back(std::move(p));
        }
        if (withRoadGrades) {
            // 校内道路纵坡修正保留已有网格分辨率。按图层、索引和原高程核验同一版地形。
            campus::Input table("assets/modeling/interior-roads/grades.tsv");
            if (!table) throw std::runtime_error("Missing campus road grade table");
            unsigned level,i,j,expected,rows=0;
            if (!(table>>expected) || !expected) throw std::runtime_error("Empty road grades");
            float x,z,oldY,newY;
            while (table>>level>>i>>j>>x>>z>>oldY>>newY) {
                if (level>patches.size()) throw std::runtime_error("Invalid campus road grade layer");
                Patch* patch=level ? &patches[level-1] : nullptr;
                unsigned cols=patch ? patch->nx : nx, lines=patch ? patch->nz : nz;
                auto& grid=patch ? patch->values : values;
                float left=patch ? patch->x0 : x0, right=patch ? patch->x1 : x1;
                float nearZ=patch ? patch->z0 : z0, farZ=patch ? patch->z1 : z1;
                if (i>=cols || j>=lines || std::abs(x-left-i*(right-left)/(cols-1))>.001f ||
                    std::abs(z-nearZ-j*(farZ-nearZ)/(lines-1))>.001f ||
                    !std::isfinite(newY) || std::abs(newY-oldY)>1.46f ||
                    std::abs(grid[j*cols+i]-oldY)>.001f)
                    throw std::runtime_error("Incompatible campus road grade baseline");
                grid[j*cols+i]=newY; ++rows;
            }
            if (!table.eof() || rows!=expected) throw std::runtime_error("Invalid road heights");
        }
    }
    float at(float x, float z) const {
        for (const Patch& p : patches)
            if (x>=p.x0 && x<=p.x1 && z>=p.z0 && z<=p.z1) return p.at(x,z);
        float u = glm::clamp((x-x0)/(x1-x0),0.0f,1.0f)*(nx-1);
        float v = glm::clamp((z-z0)/(z1-z0),0.0f,1.0f)*(nz-1);
        unsigned i = std::min(static_cast<unsigned>(u),nx-2), j = std::min(static_cast<unsigned>(v),nz-2);
        float a = u-i, b = v-j;
        float p = values[j*nx+i], q = values[j*nx+i+1];
        float r = values[(j+1)*nx+i], s = values[(j+1)*nx+i+1];
        // 与渲染网格的两片三角形使用相同插值，避免坡面上的相机高度漂移。
        return b>=a ? (1-b)*p+(b-a)*r+a*s : (1-a)*p+b*s+(a-b)*q;
    }
};

// 所有旧路面和植被只加同一份高度差。保留原铺装厚度和 UV，不改桥面及楼体。
float roadGradeDelta(float x,float z) {
    static const TerrainHeights oldTerrain(false),current;
    return current.at(x,z)-oldTerrain.at(x,z);
}

std::vector<Vertex> fitRoadMesh(const std::string& path,const char* bend=nullptr,bool groundNormals=true) {
    std::vector<Vertex> vertices=readMesh(path);
    for (Vertex& v:vertices) {
        const float x=v.p.x,z=v.p.z,dy=roadGradeDelta(x,z);
        if (dy==0.f) continue;
        v.p.y+=dy;
        if (groundNormals && v.n.y>.5f) {
            const glm::vec3 delta(roadGradeDelta(x-1,z)-roadGradeDelta(x+1,z),0,
                                  roadGradeDelta(x,z-1)-roadGradeDelta(x,z+1));
            v.n=glm::normalize(v.n+delta*(.5f*v.n.y));
        }
    }
    // 局部圆弧已经按最终坡面切片，原网格完成调坡后再插入替换面。
    if (bend) {
        std::string prefix=std::string("assets/modeling/interior-roads/bend-")+bend;
        campus::Input index(prefix+".txt");
        size_t total=0,count=0;
        if (!(index>>total>>count) || total!=vertices.size()/3 || count>total)
            throw std::runtime_error("Road bend index baseline changed: "+prefix);
        size_t cursor=0,write=0;
        for (size_t k=0;k<count;++k) {
            size_t skip;
            if (!(index>>skip) || skip<cursor || skip>=total)
                throw std::runtime_error("Invalid road patch triangle: "+prefix);
            while (cursor<skip) {
                for (int j=0;j<3;++j) vertices[write++]=vertices[3*cursor+j];
                ++cursor;
            }
            ++cursor;
        }
        for (size_t i=cursor*3;i<vertices.size();++i) vertices[write++]=vertices[i];
        vertices.resize(write);
        const auto patch=readMesh(prefix+".mesh");
        vertices.insert(vertices.end(),patch.begin(),patch.end());
    }
    return vertices;
}

// 灯杆和灯罩整体抬升，保持竖直；灌木以同一株的底心为准。
std::vector<Vertex> fitRoadFixtures(const std::string& path,size_t group) {
    std::vector<Vertex> vertices=readMesh(path);
    if (vertices.size()%group) throw std::runtime_error("Invalid roadside mesh grouping");
    for (size_t i=0;i<vertices.size();i+=group) {
        glm::dvec3 center(0.);
        for (size_t j=0;j<group;++j) center+=glm::dvec3(vertices[i+j].p);
        center/=double(group);
        const float dy=roadGradeDelta(float(center.x),float(center.z));
        for (size_t j=0;j<group;++j) vertices[i+j].p.y+=dy;
    }
    return vertices;
}

// 与地形高度表共用同一对角线，重新计算草坡局部顶点和法线。
std::vector<Vertex> landscapeTerrain(const std::string& file,const TerrainHeights& h) {
    std::vector<Vertex> mesh=fitRoadMesh(file);
    for (Vertex& v:mesh) {
        const float x=v.p.x,z=v.p.z;
        if (x < -130 || x > -80 || z < -30 || z > 70) continue;
        v.p.y=h.at(x,z);
        v.n=glm::normalize(glm::vec3(h.at(x-1,z)-h.at(x+1,z),2,h.at(x,z-1)-h.at(x,z+1)));
    }
    return mesh;
}

// 局部步道以整三角形为单位替换。其余区域仍从原来发布的道路资源中读取。
std::vector<Vertex> landscapePaths(const std::string& file) {
    std::vector<Vertex> mesh=fitRoadMesh(file,"paths");
    size_t kept=0,expected=0;
    if (mesh.size()%3) throw std::runtime_error("Incomplete path triangle");
    for (size_t i=0;i<mesh.size();i+=3) {
        bool replace=true;
        for (int j=0;j<3;++j) {
            const glm::vec3 p=mesh[i+j].p;
            replace=replace && p.x>=-145 && p.x<=-50 && p.z>=-39 && p.z<=80;
        }
        if (!replace) for (int j=0;j<3;++j) mesh[kept++]=mesh[i+j];
    }
    campus::Input count("assets/modeling/landscape/path-count.txt");
    if (!(count>>expected) || mesh.size()-kept!=expected*3)
        throw std::runtime_error("Tianren Square path baseline changed");
    mesh.resize(kept);
    return mesh;
}
