#pragma once
// 在项目实际使用的通行面上重放双向步行路线。
using WalkRoutes = std::map<std::string,std::vector<glm::vec3>>;

WalkRoutes readWalkRoutes(const char* filename) {
    campus::Input input(filename);
    if (!input) throw std::runtime_error("Missing entry routes");
    WalkRoutes routes;
    std::string line;
    while (std::getline(input,line)) {
        if (line.empty() || line[0]=='#') continue;
        std::istringstream row(line); std::string tag,id; glm::vec3 p;
        if (!(row>>tag>>id>>p.x>>p.y>>p.z) || tag!="P" ||
            !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::runtime_error("Invalid entry route");
        for (char c:id) if (!(std::isalnum(static_cast<unsigned char>(c)) || c=='_'))
            throw std::runtime_error("Invalid entry route ID");
        routes[id].push_back(p);
    }
    return routes;
}

// 使用实际相机的高度选择逻辑，逐点核验元平的上、下楼路线。
int verifyEntryWalk(const char* filename,size_t minimumRoutes,int groundMode) {
    const WalkRoutes routes=readWalkRoutes(filename);
    if (routes.size()<minimumRoutes) throw std::runtime_error("Incomplete entry routes");
    TerrainHeights terrain; WalkSurfaces walking;
    bool passed=true; std::ostringstream report;
    report << std::setprecision(9) << "{\"routes\":["; bool first=true;
    for (const auto& route:routes) {
        if (route.second.size()<2) throw std::runtime_error("Entry route has too few samples");
        if (!first) report << ','; first=false;
        report << "{\"id\":\"" << route.first << "\",\"samples\":" << route.second.size() << ",\"directions\":[";
        for (int reverse=0;reverse<2;++reverse) {
            if (reverse) report << ',';
            const glm::vec3 start=reverse ? route.second.back() : route.second.front();
            const float startGround=terrain.at(start.x,start.z);
            const bool groundedStart=groundMode==1 || (groundMode==2 && !reverse);
            float previous=groundedStart ? startGround : start.y;
            if (groundedStart && std::abs(start.y-startGround)>.12f)
                throw std::runtime_error("Entry route endpoint is not grounded");
            float maxError=0,maxRise=0,maxDrop=0; size_t failures=0,firstFailure=0;
            for (size_t i=0;i<route.second.size();++i) {
                const glm::vec3& p=route.second[reverse ? route.second.size()-1-i : i];
                const float actual=walking.at(p.x,p.z,previous,terrain.at(p.x,p.z));
                const float error=std::abs(actual-p.y);
                // 5 mm 容差小于铺面离地量，避免仅靠地形兜底也被误判为踏面匹配。
                if (error>.005f || std::abs(actual-previous)>.31f) { if (!failures) firstFailure=i; ++failures; }
                maxError=std::max(maxError,error);
                maxRise=std::max(maxRise,actual-previous);maxDrop=std::max(maxDrop,previous-actual);
                previous=actual;
            }
            passed=passed && failures==0;
            report << "{\"reverse\":" << (reverse ? "true" : "false") << ",\"max_foot_error_m\":" << maxError
                   << ",\"max_rise_m\":" << maxRise << ",\"max_drop_m\":" << maxDrop
                   << ",\"failures\":" << failures << ",\"first_failure_sample\":" << firstFailure << '}';
        }
        report << "]}";
    }
    report << "],\"status\":\"" << (passed ? "passed" : "failed")
           << "\",\"ground_mode\":" << groundMode
           << ",\"tolerance_m\":0.005,\"max_allowed_step_m\":0.31}\n";
    std::cout << report.str(); return passed ? 0 : 1;
}

int verifyAvatarWalk() {
    const std::string crossing=std::string(roadDetailRuntime)+"walk-routes.tsv";
    const std::string gym=yuanpingInstalled() ? std::string(yuanpingRuntime)+"entry-routes.tsv"
                                             : "assets/campus-yuanping-entry-routes.tsv";
    const std::string south=std::string(southCampusRuntime)+"walk-routes.tsv";
    std::vector<std::string> fixtures={crossing,gym,"assets/campus-north-library-upper-routes.tsv"};
    const char* ligongBridgeRoute="assets/modeling/gate-details/ligong-footbridge-walk-routes.tsv";
    if (campus::exists(ligongBridgeRoute)) fixtures.push_back(ligongBridgeRoute);
    const char* liyeBridgeRoute="assets/modeling/gate-details/liye-footbridge-walk-routes.tsv";
    if (campus::exists(liyeBridgeRoute)) fixtures.push_back(liyeBridgeRoute);
    const char* liyanOverpassRoute="assets/modeling/gate-details/liyan-overpass-walk-routes.tsv";
    if (campus::exists(liyanOverpassRoute)) fixtures.push_back(liyanOverpassRoute);
    const char* shennanRoute="assets/modeling/gate-details/shennan-footway-walk-routes.tsv";
    if (campus::exists(shennanRoute)) fixtures.push_back(shennanRoute);
    const char* baishiLiftRoute="assets/modeling/gate-details/baishi-lift-walk-routes.tsv";
    if (campus::exists(baishiLiftRoute)) fixtures.push_back(baishiLiftRoute);
    const char* lixinStationRoute="assets/modeling/gate-details/lixin-station-c-walk-routes.tsv";
    if (campus::exists(lixinStationRoute)) fixtures.push_back(lixinStationRoute);
    fixtures.push_back("assets/modeling/landscape/routes.tsv");
    fixtures.push_back("assets/modeling/interior-roads/routes.tsv");
    if (southCampusInstalled()) fixtures.push_back(south);
    const TerrainHeights terrain;
    const WalkSurfaces walking;
    if (campus::exists("assets/modeling/gate-details/ligong-north_perimeter_rock_slab_base.mesh")) {
        // 北侧围栏两边都应挡人，西端保留的地库开口仍可穿过。
        const auto footAt=[&](float x,float z) { return glm::vec3(x,terrain.at(x,z),z); };
        const glm::vec3 north=footAt(100.f,-717.8f),south=footAt(100.f,-715.8f);
        if (!walking.blocksAvatar(north,south) || !walking.blocksAvatar(south,north) ||
            walking.blocksAvatar(footAt(5.f,-716.f),footAt(5.f,-712.f))) {
            std::cerr << "North boundary blocked an opening or let the avatar through a fence.\n";
            return 1;
        }
        State actor;
        actor.avatar=true;
        actor.position=north+glm::vec3(0,1.8f,0);
        actor.yaw=90.f;
        for (int i=0;i<40;++i) moveAvatar(actor,terrain,walking,.05f,true,false,false,false);
        if (actor.position.z<=north.z+.10f || actor.position.z>=-716.8f) {
            std::cerr << "Avatar did not approach and stop outside the north fence.\n";
            return 1;
        }
        std::cout << "North boundary stopped the avatar and preserved the garage opening.\n";
    }
    if (campus::exists("assets/modeling/gate-details/zhicheng-retained_short_wing_railing_frames.mesh") &&
        !walking.blocksAvatar({281.2f,1.99f,657.8f},{282.2f,1.99f,657.8f})) {
        std::cerr << "Zhi Cheng gate railing did not stop the avatar.\n";
        return 1;
    }
    if (campus::exists("assets/modeling/gate-details/gaoxin-south-edge-entry_guard_glass.mesh")) {
        if (!walking.blocksAvatar({-21.4f,2.42f,801.f},{-20.4f,2.42f,801.f}) ||
            !walking.blocksAvatar({-20.4f,2.42f,801.f},{-21.4f,2.42f,801.f}) ||
            walking.blocksAvatar({-21.4f,2.42f,803.f},{-20.4f,2.42f,803.f})) {
            std::cerr << "Shenda South station glass guard did not preserve its passage.\n";
            return 1;
        }
        std::cout << "Station glass stopped the avatar from both sides and left the end clear.\n";
    }
    // 验证广场通道和实体边界，避免只测沿路线的高度而遗漏穿模。
    const float plazaY=terrain.at(-108,36)+.27f;
    const auto tree=campusTreePositions().back();
    const glm::vec3 trunk(tree.x,tree.y,tree.z);
    if (!walking.blocksAvatar(trunk-glm::vec3(1,0,0),trunk+glm::vec3(1,0,0)) ||
        !walking.blocksAvatar({-108,plazaY,31.5f},{-108,plazaY,33.5f}) ||
        walking.blocksAvatar({-108,plazaY,30.5f},{-109,plazaY,30.5f}) ||
        !walking.blocksAvatar({-381.5f,9.83f,188.f},{-381.5f,9.83f,186.f})) {
        std::cerr << "Landscape collision or open path check failed.\n";
        return 1;
    }
    size_t routes=0,samples=0;
    float rise=0;
    for (const auto& path : fixtures) {
        for (const auto& route : readWalkRoutes(path.c_str())) {
            if (path==south && route.first.find("zhiteng_detail_")!=0) continue;
            if (route.second.size()<2) throw std::runtime_error("Avatar route has too few samples");
            for (bool reverse : {false,true}) {
                ++routes;
                State actor;
                actor.avatar=true;
                actor.position=(reverse ? route.second.back() : route.second.front())+glm::vec3(0,1.8f,0);
                moveAvatar(actor,terrain,walking,0,false,false,false,false);
                for (size_t k=1;k<route.second.size();++k) {
                    const glm::vec3 target=route.second[reverse ? route.second.size()-1-k : k];
                    const glm::vec2 delta(target.x-actor.position.x,target.z-actor.position.z);
                    const float length=glm::length(delta);
                    const int steps=std::max(1,static_cast<int>(std::ceil(length/(AvatarMotion::walkSpeed()*.045f))));
                    const float before=actor.position.y;
                    if (length>.0001f) {
                        actor.yaw=glm::degrees(std::atan2(delta.y,delta.x));
                        for (int j=0;j<steps;++j)
                            moveAvatar(actor,terrain,walking,length/(AvatarMotion::walkSpeed()*steps),true,false,false,false);
                    }
                    const glm::vec3 foot=actor.position-glm::vec3(0,1.8f,0);
                    if (glm::distance(foot,target)>.025f) {
                        std::cerr << "Avatar cannot follow " << route.first << " at sample " << k
                                  << " reverse=" << reverse << " error=" << glm::distance(foot,target)
                                  << std::setprecision(9) << " actual " << foot.x << "," << foot.y << "," << foot.z
                                  << " target " << target.x << "," << target.y << "," << target.z << '\n';
                        return 1;
                    }
                    rise=std::max(rise,std::abs(actor.position.y-before));
                    ++samples;
                }
                const glm::vec3 end=actor.position;
                const float phase=actor.gaitPhase;
                moveAvatar(actor,terrain,walking,.25f,false,false,false,false);
                if (actor.position!=end || actor.walkBlend!=0 || actor.gaitPhase!=phase) return 1;
            }
        }
    }
    std::cout << "Avatar walk passed " << routes << " directed routes, " << samples
              << " samples, largest step " << rise << " m.\n";
    return 0;
}
