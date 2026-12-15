#pragma once
// 一次加载校园，用同一组相机表复核路边立面、种植带和路口。图像写到相机表同目录。
// 每行：文件名（不含扩展名）、光照 0/1/2、机位号。机位 0 后为相机和目标的 xyz。
void reviewStreetViews(Renderer& r, GLFWwindow* window,const std::string& file,bool shadows){
    // 机位表由检验脚本临时生成，位置与安装的模型包无关。
    std::ifstream input(file);
    if(!input)throw std::runtime_error("Cannot read street cameras: "+file);
    std::string row;
    const std::string out=file.substr(0,file.find_last_of("/\\")+1);
    int w,h;glfwGetFramebufferSize(window,&w,&h);
    if(w<=0 || h<=0)throw std::runtime_error("Invalid street review framebuffer");
    std::set<std::string> names;
    while(std::getline(input,row)){
        if(row.empty()||row[0]=='#')continue;
        std::string name,tail;
        int mode,view;
        std::istringstream in(row);
        if(!(in>>name>>mode>>view) || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos
           || !names.insert(name).second || mode<0 || mode>2 || view<0 || view>LAST_CAMPUS_VIEW)
            throw std::runtime_error("Invalid street review row: "+row);
        State s;
        if(view)resetView(s,view);
        else{
            glm::vec3 p,q;
            if(!(in>>p.x>>p.y>>p.z>>q.x>>q.y>>q.z) || !std::isfinite(glm::distance(p,q)) ||
                glm::distance(glm::vec2(p.x,p.z),glm::vec2(q.x,q.z))<.001f)
                throw std::runtime_error("Invalid street camera: "+row);
            aimCamera(s,p,q);
        }
        if(in>>tail)throw std::runtime_error("Unexpected camera data: "+row);
        s.placeNames=false;s.clock.preset(mode);s.shadows=shadows;
        for(int i=0;i<2;++i){
            render(r,s,w,h,1.25f,true);glFinish();
            if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("OpenGL error for "+name);
        }
        saveScreenshot(out+name+".ppm",w,h);
        std::cout<<"Street frame "<<name<<" at "<<s.position.x<<" "<<s.position.y<<" "<<s.position.z<<"\n"<<std::flush;
    }
    if(names.empty())throw std::runtime_error("Empty street camera list");
    std::cout<<"Rendered "<<names.size()<<" street views.\n";
}

// 逐实例验证变换、裁剪范围和资源。使用人物实际所用的碰撞测试双向走过校内各段人行道。
int checkStreetDetails(){
    using namespace streets;
    const Layout layout;
    std::map<std::string,std::pair<glm::vec3,glm::vec3>> bounds;
    std::set<std::string> maps;
    for(const Batch& b:layout.batches){
        if(!bounds.count(b.shape)){
            const auto vertices=readMesh(folder+b.shape+".mesh");
            glm::vec3 lo(1.e7f),hi(-1.e7f);
            for(const Vertex& v:vertices){
                if(std::abs(glm::length(v.n)-1.f)>.006f)throw std::runtime_error("Invalid street normal");
                lo=glm::min(lo,v.p);hi=glm::max(hi,v.p);
            }
            bounds.emplace(b.shape,std::make_pair(lo,hi));
        }
        if(b.texture!="-" && maps.insert(b.texture).second){
            campus::Input t(folder+b.texture+".rgba",std::ios::binary);
            std::uint32_t header[2]={};
            t.read(reinterpret_cast<char*>(header),8);
            t.seekg(0,std::ios::end);
            if(!t || header[0]!=512 || header[1]!=512 || t.tellg()!=std::streamoff(8+512*512*4))
                throw std::runtime_error("Bad street texture: "+b.texture);
        }
        const auto& bb=bounds.at(b.shape);
        for(size_t j=b.first;j<b.first+b.count;++j){
            const auto& m=layout.instances[j];
            for(int row=0;row<3;++row){
                float lo=m.row[row][3],hi=lo;
                for(int col=0;col<3;++col){
                    float a=m.row[row][col]*bb.first[col],z=m.row[row][col]*bb.second[col];
                    lo+=std::min(a,z);hi+=std::max(a,z);
                }
                if(!(lo>=b.low[row] && hi<=b.high[row]))
                    throw std::runtime_error("Invalid street bounds for "+b.district+" / "+b.shape);
            }
        }
    }
    auto terrain=TerrainHeights();
    WalkSurfaces walking;
    const auto& siting=sites();
    for(const auto* list:{&siting.trees,&siting.fixtures})for(const glm::vec4& p:*list){
        if(std::abs(terrain.at(p.x,p.z)-p.y)>.002f)
            throw std::runtime_error("Street fixture does not match terrain");
        glm::vec3 c(p);
        if(!walking.blocksAvatar(c-glm::vec3(.66f,0,0),c+glm::vec3(.66f,0,0)))
            throw std::runtime_error("Missing street object collision");
    }
    // 以已发布的铺面横断面为准，避开过街落差和台阶，专门检查新增设施两侧的连续通行。
    const glm::vec4 walks[]={
        {186,639.48f,232,639.06f},{186,644.35f,233,644.44f},
        {186,629.65f,246,629.10f},{171.6f,564,171.7f,612},
        {214,-49.62f,259,-46.87f},{215,-42.5f,258,-39.89f},
        {-430.94f,524,-430.87f,547},{-430.86f,549,-430.69f,573},
        {-430.6f,575,-430.53f,593},{-288,509.75f,-259,502.76f},
        {-430.84f,-127,-424.26f,-190},{-274,-605.31f,-249,-605.31f},
        {142,-527.65f,201,-528.66f},{141,-520.53f,201,-521.55f},
        {159,-412.06f,218,-429.79f},{160,-419.79f,218,-437.20f},
        {511.49f,288.5f,510.55f,304.2f},{74.2f,80.1f,79.2f,105.3f},
        {204,654.25f,248,654.20f},{205.5f,655.57f,249,655.5f},
        {416,281.77f,450,281.67f},{406,284.38f,456,284.15f},
    };
    int count=0;
    float maxStep=0;
    for(size_t index=0;index<sizeof(walks)/sizeof(walks[0]);++index){
        const auto& v=walks[index];
        glm::vec2 a(v.x,v.y),b(v.z,v.w);
        int n=int(std::ceil(glm::distance(a,b)/.075f));
        for(int reverse=0;reverse<2;++reverse){
            glm::vec3 last;
            for(int k=0;k<=n;++k){
                glm::vec2 p=glm::mix(a,b,float(k)/n);
                float ground=terrain.at(p.x,p.y);
                float y=walking.at(p.x,p.y,k?last.y:ground,ground);
                glm::vec3 here(p.x,y,p.y);
                if(k && (std::abs(y-last.y)>.31f || walking.blocksAvatar(last,here))){
                    std::cerr<<"Blocked street path "<<index<<" at "<<p.x<<","<<p.y<<" from "<<last.y<<" to "<<y<<"\n";
                    return 1;
                }
                if(k)maxStep=std::max(maxStep,std::abs(y-last.y));
                last=here;++count;
            }
            std::swap(a,b);
        }
    }
    // 原地形与铺装高度必须有差异，避免通行测试只是在裸地上通过。
    for(glm::vec3 p:{glm::vec3(211,.055f,639.2f),glm::vec3(-431.2f,.07f,538),glm::vec3(-268,.055f,-605.25f)}){
        const float ground=terrain.at(p.x,p.z);
        if(std::abs(walking.at(p.x,p.z,ground,ground)-ground-p.y)>.006f)
            throw std::runtime_error("Street sidewalk was not selected");
    }
    std::cout<<"Street check passed: "<<layout.instances.size()<<" instances, "<<bounds.size()
             <<" prototypes, "<<maps.size()<<" textures, "<<siting.trees.size()<<" trees, "
             <<siting.fixtures.size()<<" obstacle samples, "<<siting.lights.size()<<" local lights.\n"
             <<"Walked "<<2*sizeof(walks)/sizeof(walks[0])<<" directed street paths with "
             <<count<<" samples. Largest step "<<maxStep<<" m.\n";
    return 0;
}
