#pragma once
// 桥面、台阶、步道、碰撞边界及人物贴地移动。
class WalkSurfaces {
    struct Face {
        glm::vec3 a,b,c;
        float minX,maxX,minZ,maxZ;
        bool replacesGround;
    };
    std::vector<Face> faces;
    std::map<std::pair<int,int>,std::vector<size_t>> footprintCells;
    size_t pavementStart=0;
    struct Boundary {
        glm::vec3 low,high;
        std::vector<Face> sides;
    };
    std::vector<Boundary> boundaries;
    size_t perimeterCount=0;
    std::map<std::pair<int,int>,std::vector<glm::vec4>> trunks;
    static int treeCell(float x) { return static_cast<int>(std::floor(x/12.f)); }
    bool hitsTrunk(const glm::vec3& from,const glm::vec3& to) const {
        // 在 12 m 网格中检测人物扫过的线段。忽略桥板下的树干；误入树心仍允许向外走。
        const glm::vec2 a(from.x,from.z),b(to.x,to.z),d=b-a;
        glm::vec2 low=glm::min(a,b)-glm::vec2(1.5f),high=glm::max(a,b)+glm::vec2(1.5f);
        for (int i=treeCell(low.x);i<=treeCell(high.x);++i) for (int j=treeCell(low.y);j<=treeCell(high.y);++j) {
            auto cell=trunks.find({i,j});
            if (cell==trunks.end()) continue;
            for (const auto& tree:cell->second) {
                glm::vec2 q(tree.x,tree.z);
                float t=glm::clamp(glm::dot(q-a,d)/glm::dot(d,d),0.f,1.f);
                float y=from.y+t*(to.y-from.y);
                if (y>tree.y+2.12f*tree.w || y+1.6f<tree.y-.12f) continue;
                float r=.16f+.23f*tree.w;
                glm::vec2 gap=a+t*d-q;
                if (t>0 && glm::dot(gap,gap)<r*r) return true;
            }
        }
        return false;
    }
    void addBoundary(const std::string& path) {
        const auto vertices=readMesh(path);
        if (vertices.empty()) return;
        Boundary boundary{vertices.front().p,vertices.front().p,{}};
        for (size_t i=0;i+2<vertices.size();i+=3) {
            const glm::vec3 a=vertices[i].p,b=vertices[i+1].p,c=vertices[i+2].p;
            const glm::vec3 low=glm::min(a,glm::min(b,c)),high=glm::max(a,glm::max(b,c));
            boundary.low=glm::min(boundary.low,low);
            boundary.high=glm::max(boundary.high,high);
            boundary.sides.push_back({a,b,c,low.x,high.x,low.z,high.z,false});
        }
        boundaries.push_back(std::move(boundary));
    }
    static bool hitsBoundaryFace(const Face& face,const glm::vec3& from,const glm::vec3& direction,
                                 const glm::vec3& across,float run,float grade) {
        // 在人物坐标内把三角形裁到扫掠盒中。薄玻璃和横杆也参与，开口保持畅通。
        glm::vec3 polygon[12], clipped[12];
        int count=0;
        for (const glm::vec3& vertex : {face.a,face.b,face.c}) {
            const glm::vec3 p=vertex-from;
            const float forward=glm::dot(p,direction);
            polygon[count++]={forward,p.y-forward*grade,glm::dot(p,across)};
        }
        const glm::vec3 low(.015f,.09f,-.14f),high(run,1.22f,.14f);
        for (int plane=0;plane<6;++plane) {
            const int axis=plane/2;
            const bool upper=plane%2!=0;
            const float bound=upper ? high[axis] : low[axis];
            int kept=0;
            for (int i=0;i<count;++i) {
                const glm::vec3& a=polygon[i];
                const glm::vec3& b=polygon[(i+1)%count];
                const bool aInside=upper ? a[axis]<=bound : a[axis]>=bound;
                const bool bInside=upper ? b[axis]<=bound : b[axis]>=bound;
                if (aInside) clipped[kept++]=a;
                if (aInside!=bInside) clipped[kept++]=glm::mix(a,b,(bound-a[axis])/(b[axis]-a[axis]));
            }
            if (!kept) return false;
            std::copy(clipped,clipped+kept,polygon);
            count=kept;
        }
        return true;
    }
    void addFaces(const std::vector<Vertex>& vertices,bool replacesGround=false) {
        for (size_t i=0;i+2<vertices.size();i+=3) {
            const Vertex &a=vertices[i], &b=vertices[i+1], &c=vertices[i+2];
            if (std::min(a.n.y,std::min(b.n.y,c.n.y))<.7f) continue;
            float area=(b.p.z-c.p.z)*(a.p.x-c.p.x)+(c.p.x-b.p.x)*(a.p.z-c.p.z);
            if (std::abs(area)<.00001f) continue;
            Face f={a.p,b.p,c.p,std::min(a.p.x,std::min(b.p.x,c.p.x)),
                    std::max(a.p.x,std::max(b.p.x,c.p.x)),std::min(a.p.z,std::min(b.p.z,c.p.z)),
                    std::max(a.p.z,std::max(b.p.z,c.p.z)),replacesGround};
            faces.push_back(f);
        }
    }
    void add(const char* path,bool replacesGround=false) {addFaces(readMesh(path),replacesGround);}
    void addPaving(std::istream& table,const char* expected,const std::vector<Vertex>& mesh) {
        std::string name;
        size_t count,n,face;
        if(!(table>>name>>count>>n) || name!=expected || count!=mesh.size()/3 || n>count)
            throw std::runtime_error(std::string("Street walk baseline changed: ")+expected);
        std::vector<Vertex> selected;
        selected.reserve(3*n);
        for(size_t i=0;i<n;++i){
            if(!(table>>face) || face>=count)throw std::runtime_error("Invalid street pavement face");
            selected.insert(selected.end(),mesh.begin()+face*3,mesh.begin()+face*3+3);
        }
        addFaces(selected);
    }
public:
    WalkSurfaces() {
        for (const auto& tree:campusTreePositions())
            trunks[{treeCell(tree.x),treeCell(tree.z)}].push_back(tree);
        const TerrainHeights terrain;
        for (const auto& p:plazaPalms)
            trunks[{treeCell(p.x),treeCell(p.y)}].push_back({p.x,terrain.at(p.x,p.y),p.y,.76f});
        for(const auto* group:{&streets::sites().trees,&streets::sites().fixtures,
                               &wenshan::sites().trees,&wenshan::sites().posts,&zhili::sites().posts})
            for(const auto& p:*group)
                trunks[{treeCell(p.x),treeCell(p.z)}].push_back(p);
        for(const auto& p:campusLight::siteLamps())
            trunks[{treeCell(p.x),treeCell(p.z)}].push_back({p.x,p.y,p.z,.59f});
        // 实体边界直接使用已发布的墙身与基座，开口由原网格保留。
        campus::Input index(campusGateIndex());
        std::string row;
        while (std::getline(index,row)) {
            std::istringstream line(row);
            std::string type,group,material,mesh;
            if (!(line>>type>>group>>material>>mesh) || type!="L") continue;
            const bool campusWall=mesh.find("north_perimeter_rock_slab_base.mesh")!=std::string::npos ||
                                  mesh.find("low_campus_wall.mesh")!=std::string::npos;
            const bool roadsidePlinth=(group=="nanhai-boundary" || group=="liye-south-fence") &&
                                       mesh.find("continuous_plinth.mesh")!=std::string::npos;
            const bool retainingWall=group=="guimiao-boundary" && mesh.find("retaining_wall.mesh")!=std::string::npos;
            const bool gateRail=mesh.find("short_wing_railing_frames.mesh")!=std::string::npos ||
                                mesh.find("verge_iron_railing.mesh")!=std::string::npos;
            const bool approachRail=material=="glass_guard" ||
                                    mesh.find("white-vertical-pedestrian-railing.mesh")!=std::string::npos ||
                                    mesh.find("vertical-steel-guardrails.mesh")!=std::string::npos ||
                                    mesh.find("double-height-rails.mesh")!=std::string::npos ||
                                    mesh.find("stainless-ramp-rails.mesh")!=std::string::npos;
            if (campusWall || roadsidePlinth || retainingWall || gateRail || approachRail) addBoundary("assets/"+mesh);
        }
        perimeterCount=boundaries.size();
        addFaces(zhili::bridgeAtLanding(false));
        // 深大北天桥只注册已铺好的楼梯踏面和桥板，地面仍可在桥下通行。
        const char* ligongFootbridgeWalk = "assets/modeling/gate-details/ligong-footbridge-walk.mesh";
        if (campus::exists(ligongFootbridgeWalk)) add(ligongFootbridgeWalk);
        const char* liyeFootbridgeWalk = "assets/modeling/gate-details/liye-footbridge-walk.mesh";
        if (campus::exists(liyeFootbridgeWalk)) {
            add(liyeFootbridgeWalk);
            add("assets/modeling/gate-details/liye-footbridge-landing-path.mesh");
        }
        const char* liyanOverpassWalk="assets/modeling/gate-details/liyan-overpass-walk.mesh";
        if (campus::exists(liyanOverpassWalk)) add(liyanOverpassWalk);
        // 深南大道的市政步道与两端已安装的铺装按同一地表接缝行走。
        const char* shennanFootway = "assets/modeling/gate-details/shennan-footway-paving.mesh";
        if (campus::exists(shennanFootway)) {
            add(shennanFootway);
            add("assets/modeling/gate-details/nanhai-interchange-outside-footpath.mesh");
            add("assets/modeling/gate-details/ligong-footbridge-landing-path.mesh");
        }
        const char* baishiLiftWalk = "assets/modeling/gate-details/baishi-lift-walk.mesh";
        if (campus::exists(baishiLiftWalk)) add(baishiLiftWalk,true);
        const char* lixinStationWalk = "assets/modeling/gate-details/lixin-station-c-walk.mesh";
        if (campus::exists(lixinStationWalk)) add(lixinStationWalk,true);
        if (zhichengRoadInstalled()) {
            // 校内外车道交接使用同一套可见三角面复核。
            add((std::string(zhichengRoadRuntime)+"road-walk.mesh").c_str(),true);
        }
        if (roadDetailInstalled()) {
            // 沿斑马线只登记实际接路面和同一条横道内的沥青标高。
            add((std::string(roadDetailRuntime)+"crossing-walk.mesh").c_str(),true);
            add((std::string(roadDetailRuntime)+"crossing-existing-walk.mesh").c_str());
        }
        if (southCampusInstalled()) {
            // 场地铺装和高架桥面取自已验收资产。室内楼板和屋顶不作为地面。
            add((std::string(southCampusRuntime)+"ground-walk.mesh").c_str(),true);
            add((std::string(southCampusRuntime)+"raised-walk.mesh").c_str(),true);
            add((std::string(southCampusRuntime)+"existing-walk.mesh").c_str());
        }
        add("assets/campus-zhounan-lower.mesh");
        add("assets/campus-zhounan-zhai-treads.mesh");
        add("assets/campus-zhai-paving.mesh");
        if (!southCampusInstalled()) add("assets/campus-zhiyi-skywalk.mesh");
        if (!southCampusInstalled()) add("assets/campus-zhili-high-walkways.mesh");
        add("assets/campus-network-stairs.mesh");
        // 元平入口与二层外梯：只加入踏面/平台，不把屋盖当作可行走层。
        add(yuanpingInstalled() ? (std::string(yuanpingRuntime)+"entry-walk.mesh").c_str()
                                : "assets/campus-yuanping-entry-walk.mesh");
        add("assets/campus-stadium-entry-walk.mesh");
        add("assets/campus-stadium-surface.mesh");
        if (stadiumInstalled()) {
            // 新看台只将复核过的通道踏面加入贴地查询。
            add((std::string(stadiumRuntime)+"aisle-walk.mesh").c_str(),true);
        }
        if (archiveInstalled()) {
            // 灰石前场接现有人行道，入口门槛和门厅采用 Blender 的可见标高。
            add((std::string(archiveRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(archiveRuntime)+"south-sidewalk.mesh").c_str());
        }
        if (huiwenInstalled()) {
            // H3 台阶与门洞的步行标高来自实绘铺装，接头外继续使用校园步道。
            add((std::string(huiwenRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(huiwenRuntime)+"existing-walk.mesh").c_str());
        }
        if (huideInstalled()) {
            // 两座入口仅使用导出的踏面和门廊平台，原人行道供接头外通行。
            add((std::string(huideRuntime)+"entries-walk.mesh").c_str(),true);
            add((std::string(huideRuntime)+"existing-sidewalks.mesh").c_str());
        }
        if (huiyuInstalled()) {
            // 按总平面图设置的西侧入口使用真实导出的铺装和门槛标高。
            add((std::string(huiyuRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(huiyuRuntime)+"west-sidewalk.mesh").c_str());
        }
        if (huicuiInstalled()) {
            // 两处入口的踏步、前场和门厅按 Blender 可见地面选择脚下标高。
            add((std::string(huicuiRuntime)+"north-walk.mesh").c_str(),true);
            add((std::string(huicuiRuntime)+"sidewalk-walk.mesh").c_str());
        }
        if (wuyuzhangInstalled()) {
            // 吴玉章楼门廊、石阶及连接铺装取 Blender 网格标高。
            add((std::string(wuyuzhangRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(wuyuzhangRuntime)+"existing-walk.mesh").c_str());
        }
        if (huiyiInstalled()) {
            // 地面接段可替换地形标高。露台和外梯只在脚下可达时参与选择。
            add((std::string(huiyiRuntime)+"lower-walk.mesh").c_str(),true);
            add((std::string(huiyiRuntime)+"upper-walk.mesh").c_str());
            add((std::string(huiyiRuntime)+"existing-walk.mesh").c_str());
        }
        if (beixiaInstalled()) {
            // 仅加入池岸、接路与看台踏面，水面和池底不参与步行高度选择。
            add((std::string(beixiaRuntime)+"poolside-walk.mesh").c_str(),true);
            add((std::string(beixiaRuntime)+"rear-sidewalk.mesh").c_str());
        }
        if (zhirouInstalled()) {
            // 屋顶球场独立参与贴地跟随，地面入口用相应的踏面和原人行道。
            add((std::string(zhirouRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(zhirouRuntime)+"entry-sidewalk.mesh").c_str());
            add((std::string(zhirouRuntime)+"roof-walk.mesh").c_str());
        }
        if (huiyanInstalled()) {
            // 汇研楼的前场、入门踏步及西侧接路采用 Blender 导出的可见踏面。
            add((std::string(huiyanRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(huiyanRuntime)+"west-sidewalk.mesh").c_str());
        }
        if (golfInstalled()) {
            // 两层击球廊和外梯共用可达标高选择。北端斜道仍与原人行道衔接。
            add((std::string(golfRuntime)+"pavilion-walk.mesh").c_str(),true);
            add((std::string(golfRuntime)+"north-sidewalk.mesh").c_str());
        }
        add("assets/campus-north-library-entry-walk.mesh");
        add("assets/modeling/landscape/walk.mesh");
        add("assets/modeling/interior-roads/walk.mesh");
        addBoundary("assets/modeling/interior-roads/post.mesh");
        add("assets/campus-wenshan-terraces.mesh");
        addBoundary("assets/modeling/landscape/seating.mesh");
        addBoundary("assets/modeling/landscape/edging.mesh");
        addBoundary("assets/modeling/landscape/posts.mesh");
        addBoundary("assets/modeling/landscape/poles.mesh");
        addBoundary("assets/modeling/landscape/basin.mesh");
        add("assets/campus-north-library-upper-walk.mesh");
        add("assets/campus-huixing-entry-walk.mesh");
        add("assets/campus-lide-corridor-paving.mesh");
        if (kaifengInstalled()) {
            add((std::string(kaifengRuntime)+"restaurant-walk.mesh").c_str(),true);
            add((std::string(kaifengRuntime)+"existing-paths.mesh").c_str());
        } else {
            add("assets/campus-kaifeng-stairs.mesh");
            add("assets/campus-kaifeng-apron.mesh");
            add("assets/campus-kaifeng-interior.mesh");
        }
        if (litianInstalled()) {
            // 新踏面内的可见地形已裁开。以实际踏面作为这块地面的步行高度。
            add((std::string(litianRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(litianRuntime)+"sidewalk-walk.mesh").c_str());
        }
        if (eastCanteensInstalled()) {
            add((std::string(eastCanteenRuntime)+"canteen-entry-walk.mesh").c_str(),true);
            add((std::string(eastCanteenRuntime)+"existing-alley-walk.mesh").c_str());
        }
        if (eastDormsInstalled()) {
            add((std::string(eastDormRuntime)+"dorm-approach-walk.mesh").c_str(),true);
            add((std::string(eastDormRuntime)+"dorm-existing-sidewalk-walk.mesh").c_str());
        }
        if (newZhaiInstalled()) {
            // 新斋接头贴合原地面，与保留下来的廊下铺装共用高度选择。
            add((std::string(newZhaiRuntime)+"entry-walk.mesh").c_str());
            add((std::string(newZhaiRuntime)+"existing-sidewalk-walk.mesh").c_str());
        }
        if (benyuanInstalled()) {
            // 前场和侧坡共享平台，步行时选裁切区内脚下可达的最高铺面。
            add((std::string(benyuanRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(benyuanRuntime)+"entry-existing-sidewalk.mesh").c_str(),true);
        }
        if (lingxiaoInstalled()) {
            // 东侧接头和两段台阶覆盖局部裁开的原地面。
            add((std::string(lingxiaoRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(lingxiaoRuntime)+"entry-existing-sidewalk.mesh").c_str(),true);
        }
        if (milanInstalled()) {
            // 米兰斋入口缓坡与原人行道共用步行高程。
            add((std::string(milanRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(milanRuntime)+"entry-existing-sidewalk.mesh").c_str(),true);
        }
        if (internationalInstalled()) {
            // 留学生楼石阶接入既有园路，裁切范围内沿实际踏面行走。
            add((std::string(internationalRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(internationalRuntime)+"entry-existing-path.mesh").c_str(),true);
        }
        if (huiguangInstalled()) {
            // 东侧入口和内院使用模型铺面，封闭的跨路连廊不参与步行。
            add((std::string(huiguangRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(huiguangRuntime)+"entry-existing-sidewalk.mesh").c_str(),true);
            add((std::string(huiguangRuntime)+"courtyard-walk.mesh").c_str(),true);
        }
        if (huizhenInstalled()) {
            // 双内院的铺面覆盖原高程。两侧连廊仍作为封闭的外观构件。
            add((std::string(huizhenRuntime)+"courtyard-walk.mesh").c_str(),true);
        }
        if (huiyuanInstalled()) {
            // 西侧汇真接口封闭，贴地行走只选择门廊铺装和北馆方向桥板。
            add((std::string(huiyuanRuntime)+"portico-walk.mesh").c_str(),true);
            add((std::string(huiyuanRuntime)+"north-link-walk.mesh").c_str());
        }
        if (huidianInstalled()) {
            // 两侧连廊到门内落脚段，高程与已加载的桥板和二层平台一致。
            add((std::string(huidianRuntime)+"bridge-landings-walk.mesh").c_str());
        }
        if (huiziInstalled()) {
            // 三处院落、A 座接路和 D 座桥板分别使用已装配的踏面。
            add((std::string(huiziRuntime)+"court-walk.mesh").c_str(),true);
            add((std::string(huiziRuntime)+"a-entry-walk.mesh").c_str(),true);
            add((std::string(huiziRuntime)+"a-existing-path-walk.mesh").c_str());
            add((std::string(huiziRuntime)+"d-bridge-walk.mesh").c_str());
        }
        if (huizhiInstalled()) {
            // 南馆只开放模型核验过的台阶、门内落脚面和跨翼桥面。
            add((std::string(huizhiRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(huizhiRuntime)+"existing-plaza-path-walk.mesh").c_str());
            add((std::string(huizhiRuntime)+"cross-wing-bridge-walk.mesh").c_str());
        }
        if (huiyunInstalled()) {
            // 同一中庭内的地面、折返梯和上层桥板按相机脚下可达的标高选择。
            add((std::string(huiyunRuntime)+"huiyun-walk.mesh").c_str(),true);
            add((std::string(huiyunRuntime)+"north-existing-walk.mesh").c_str());
        }
        if (stonePlazaInstalled()) {
            // 石砌楼外廊前场、广场、舞台与南阶均按模型踏面选择脚底高程。
            add((std::string(stonePlazaRuntime)+"plaza-walk.mesh").c_str(),true);
            add((std::string(stonePlazaRuntime)+"south-existing-walk.mesh").c_str());
        }
        if (nanqiuInstalled()) {
            add((std::string(nanqiuRuntime)+"poolside-walk.mesh").c_str(),true);
            add((std::string(nanqiuRuntime)+"south-sidewalk.mesh").c_str());
        }
        if (taoliInstalled()) {
            add((std::string(taoliRuntime)+"entry-walk.mesh").c_str(),true);
            add((std::string(taoliRuntime)+"entry-existing-path.mesh").c_str());
        }
        if (yanhuiInstalled())
            add((std::string(yanhuiRuntime)+"theatre-walk.mesh").c_str(),true);
        if (qiaoyuanOneInstalled()) {
            add((std::string(qiaoyuanOneRuntime)+"courtyard-and-entry-walk.mesh").c_str(),true);
            add((std::string(qiaoyuanOneRuntime)+"nearby-path-walk.mesh").c_str());
        }
        if (qiaoyuanTwoInstalled()) {
            add((std::string(qiaoyuanTwoRuntime)+"entrances-and-connectors-walk.mesh").c_str(),true);
            add((std::string(qiaoyuanTwoRuntime)+"existing-garden-and-paths-walk.mesh").c_str());
        }
        if (xiyuanInstalled()) {
            add((std::string(xiyuanRuntime)+"xiyuan-walk.mesh").c_str(),true);
            add((std::string(xiyuanRuntime)+"existing-storefront-walk.mesh").c_str());
        }
        if (alumniInstalled()) {
            add((std::string(alumniRuntime)+"plaza-and-stairs-walk.mesh").c_str(),true);
            add((std::string(alumniRuntime)+"south-sidewalk-walk.mesh").c_str());
        }
        const std::string spineIndex=southCampusMesh("campus-south-spine.tsv","assets/campus-south-spine.tsv");
        for (const char* index:{"assets/campus-gates.tsv","assets/campus-qiaoyuan-dorms.tsv","assets/campus-south-dorms.tsv",
                                spineIndex.c_str()}) {
            campus::Input file(index);std::string line;
            if (!file) throw std::runtime_error(std::string("Missing walkable model index: ")+index);
            while (std::getline(file,line)) {
                std::istringstream row(line);std::string tag,id,mesh;
                if (row>>tag>>id>>mesh && tag=="W" &&
                    !(qiaoyuanOneInstalled() && (id=="qiaomu" || id=="qiaolin")) &&
                    !(qiaoyuanTwoInstalled() && (id=="qiaosen" || id=="qiaoxiang" || id=="qiaowu")))
                    add(("assets/"+mesh).c_str());
            }
        }
        add((zhili::directory+"walk.mesh").c_str(),true);
        pavementStart=faces.size();
        campus::Input streetTable(streets::folder+"walk-indices.txt");
        addPaving(streetTable,"sidewalk",currentSidewalk());
        addPaving(streetTable,"paths",currentFootpaths());
        addPaving(streetTable,"shop",readMesh(xiyuanMesh("campus-xiyuan-shops-paving.mesh","assets/campus-xiyuan-shops-paving.mesh")));
        addPaving(streetTable,"shop-east",readMesh("assets/campus-xiyuan-shops-opposite-paving.mesh"));
        addPaving(streetTable,"shop-red",readMesh("assets/campus-xiyuan-shops-red-paving.mesh"));
        // 每次查询只检查当前格内的面，保留原先的遍历顺序和连桥、楼梯的优先级。
        for(size_t i=0;i<faces.size();++i){
            const auto& f=faces[i];
            for(int j=treeCell(f.minX-.001f);j<=treeCell(f.maxX+.001f);++j)
                for(int k=treeCell(f.minZ-.001f);k<=treeCell(f.maxZ+.001f);++k)
                    footprintCells[{j,k}].push_back(i);
        }
    }
    bool blocksAvatar(const glm::vec3& from,const glm::vec3& to,bool perimeterOnly=false) const {
        const glm::vec3 motion=to-from;
        const float distance=glm::length(glm::vec2(motion.x,motion.z));
        if (distance<1e-5f) return false;
        if (!perimeterOnly && hitsTrunk(from,to)) return true;
        const glm::vec3 direction(motion.x/distance,0,motion.z/distance);
        const glm::vec3 across(-direction.z,0,direction.x);
        const float run=distance+.18f,grade=glm::clamp(motion.y/distance,-1.f,1.f);
        const glm::vec3 tip=from+run*(direction+glm::vec3(0,grade,0));
        const glm::vec3 low=glm::min(from,tip)-glm::vec3(.14f,0,.14f);
        const glm::vec3 high=glm::max(from,tip)+glm::vec3(.14f,1.22f,.14f);
        const size_t end=perimeterOnly ? perimeterCount : boundaries.size();
        for (size_t i=0;i<end;++i) {
            const auto& boundary=boundaries[i];
            if (glm::any(glm::lessThan(high,boundary.low)) || glm::any(glm::greaterThan(low,boundary.high))) continue;
            for (const auto& face : boundary.sides) {
                if (face.minX>high.x || face.maxX<low.x || face.minZ>high.z || face.maxZ<low.z) continue;
                if (hitsBoundaryFace(face,from,direction,across,run,grade)) return true;
            }
        }
        return false;
    }
    // 脚底和头顶共用投影重心坐标。只把已登记的上层踏面当作净高约束。
    static bool heightOnFace(const Face& f,float x,float z,float& y) {
        if (x<f.minX-.001f || x>f.maxX+.001f || z<f.minZ-.001f || z>f.maxZ+.001f) return false;
        float denominator=(f.b.z-f.c.z)*(f.a.x-f.c.x)+(f.c.x-f.b.x)*(f.a.z-f.c.z);
        float u=((f.b.z-f.c.z)*(x-f.c.x)+(f.c.x-f.b.x)*(z-f.c.z))/denominator;
        float v=((f.c.z-f.a.z)*(x-f.c.x)+(f.a.x-f.c.x)*(z-f.c.z))/denominator;
        float w=1-u-v;
        if (std::min(u,std::min(v,w))<-.0001f) return false;
        y=u*f.a.y+v*f.b.y+w*f.c.y;
        return true;
    }
    float overhead(float x,float z,float support) const {
        float ceiling=std::numeric_limits<float>::infinity();
        const auto cell=footprintCells.find({treeCell(x),treeCell(z)});
        if (cell==footprintCells.end()) return ceiling;
        for (size_t index:cell->second) {
            float height=0;
            if (heightOnFace(faces[index],x,z,height) && height>support+1.65f)
                ceiling=std::min(ceiling,height);
        }
        return ceiling;
    }
    float at(float x, float z, float previousFoot, float ground) const {
        const float limit=previousFoot+.8f;
        float best=ground;
        float replacement=-std::numeric_limits<float>::infinity();
        bool found=ground<=limit;
        const auto cell=footprintCells.find({treeCell(x),treeCell(z)});
        if(cell==footprintCells.end())return ground;
        bool dedicated=false;
        for (size_t i:cell->second) {
            if(i>=pavementStart && dedicated)break;
            const Face& f=faces[i];
            float y=0;
            if (!heightOnFace(f,x,z,y)) continue;
            if (f.replacesGround && y<=limit) {
                replacement=std::max(replacement,y);
                continue;
            }
            if(i>=pavementStart && y>ground+.28f)continue;
            if (y<=limit && y>=ground-.05f && (!found || y>best)) {
                best=y;found=true;
                if(i<pavementStart)dedicated=true;
            }
        }
        if (std::isfinite(replacement)) return replacement;
        return found ? best : ground;
    }
};
