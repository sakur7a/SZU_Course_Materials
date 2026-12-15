#pragma once
// 检查相机、交互层级、地形数据与约定资源。
int selfTest() {
    // 验证父子矩阵组合和两个独立交互的边界，而不是仅检查函数被调用。
    glm::mat4 parent = moved(glm::mat4(1),3,0,5);
    glm::mat4 building = turned(parent,90,0,1,0);
    glm::mat4 floor = moved(building,0,4,0);
    glm::mat4 window = moved(floor,2,0,1);
    glm::mat4 frame = moved(window,0,.2f,0);
    glm::vec4 point = frame * glm::vec4(0,0,0,1);
    if (glm::length(glm::vec3(point)-glm::vec3(4,4.2f,3)) > .001f) return 1;
    State state;
    ShuttleRoute shuttleRoute;
    updateObjects(state,1.0f,false,true,false,true,shuttleRoute.length());
    if (state.armillaryAngle != 55.0f || state.busDistance != 28.0f) return 2;
    updateObjects(state,100.0f,false,false,false,true,shuttleRoute.length());
    if (std::abs(state.busDistance-shuttleRoute.length())>.01f) return 3;
    State autoShuttle; autoShuttle.busAuto=true;
    updateObjects(autoShuttle,1.0f,false,false,false,false,shuttleRoute.length());
    if (std::abs(autoShuttle.busDistance-28.0f)>.01f) return 18;
    autoShuttle.busDistance=shuttleRoute.length()-1.0f;
    updateObjects(autoShuttle,1.0f,false,false,false,false,shuttleRoute.length());
    if (autoShuttle.busAuto || std::abs(autoShuttle.busDistance-shuttleRoute.length())>.01f) return 19;
    SwanRoute swanRoute;
    SwanPose swanStart=swanRoute.pose(0,0), swanLater=swanRoute.pose(10,0);
    if (glm::length(swanLater.position-swanStart.position)<2.0f ||
        std::abs(swanStart.position.y-swanLater.position.y)>.001f ||
        std::abs(glm::length(swanStart.tangent)-1.0f)>.001f) return 20;
    State swanAnimation;
    updateObjects(swanAnimation,1.0f,false,false,false,false,shuttleRoute.length());
    swanAnimation.swansActive=false;
    updateObjects(swanAnimation,2.0f,false,false,false,false,shuttleRoute.length());
    if (std::abs(swanAnimation.swanTime-1.0f)>.001f) return 21;
    KaifengEntry kaifengEntry;
    glm::vec4 closed=kaifengEntry.leaf(glm::mat4(1),false,0)*glm::vec4(2.0f,1.0f,0,1);
    glm::vec4 opened=kaifengEntry.leaf(glm::mat4(1),false,1)*glm::vec4(2.0f,1.0f,0,1);
    if (glm::length(glm::vec3(opened-closed))<1.5f) return 22;
    State doorAnimation; doorAnimation.kaifengDoorOpen=true;
    updateObjects(doorAnimation,1.0f,false,false,false,false,shuttleRoute.length());
    if (std::abs(doorAnimation.kaifengDoor-1.0f)>.001f) return 23;
    doorAnimation.kaifengDoorOpen=false;
    updateObjects(doorAnimation,1.0f,false,false,false,false,shuttleRoute.length());
    if (std::abs(doorAnimation.kaifengDoor)>.001f) return 24;
    for (int i=0;i<TREE_BARK;++i) {
        Image img = readPPM(std::string("assets/")+textureFiles[i]+".ppm");
        if (img.width < 16 || img.height < 16) return 4;
    }
    const Image grassDetail=readPPM("assets/campus-ground-detail.ppm");
    if (grassDetail.width!=512 || grassDetail.height!=512) return 4;
    const Image shoreDistance=readPPM("assets/campus-shore-distance.ppm");
    if (shoreDistance.width!=1152 || shoreDistance.height!=2048) return 4;
    const Image curbDistance=readPPM("assets/campus-curb-distance.ppm");
    if (curbDistance.width!=1856 || curbDistance.height!=2096) return 4;
    if (readMesh("assets/tree-bark.mesh").empty() || readMesh("assets/tree-leaves.mesh").empty() || readMesh("assets/palm.mesh").empty()) return 5;
    TerrainHeights terrain;
    if (terrain.at(-126,-103) < -50 || terrain.at(-126,-103) > 150) return 6;
    // 该位置位于北夏馆局部细分地形内，防止运行时误用下方的粗网格。
    if (terrain.at(141.8f,-524.1f)<18.0f || terrain.at(141.8f,-524.1f)>20.0f) return 26;
    if (terrain.at(-302.0f,-39.1f)<24.0f || terrain.at(-302.0f,-39.1f)>25.8f) return 27;
    if (terrain.at(260.0f,-43.0f)<12.6f || terrain.at(260.0f,-43.0f)>13.3f) return 28;
    if (terrain.at(501.0f,-506.0f)<15.9f || terrain.at(501.0f,-506.0f)>16.8f) return 29;
    if (terrain.at(-264.0f,-609.0f)<25.4f || terrain.at(-264.0f,-609.0f)>26.0f) return 30;
    if (terrain.at(-287.9f,-320.6f)<29.5f || terrain.at(-287.9f,-320.6f)>30.1f) return 31;
    if (terrain.at(195.1f,-426.6f)<12.0f || terrain.at(195.1f,-426.6f)>12.5f) return 32;
    if (terrain.at(-379.0f,-94.0f)<24.5f || terrain.at(-379.0f,-94.0f)>25.3f) return 33;
    const std::vector<GateView> gateViews=readGateViews();
    if (gateViews.size()!=11 || readModelLayerSpecs(campusGateIndex()).size()<40) return 34;
    for (const auto& layer:readModelLayerSpecs("assets/campus-south-spine.tsv"))
        if (readMesh("assets/"+layer.mesh).empty() || readPPM("assets/"+layer.texture).width<16) return 38;
    for (const GateView& gate:gateViews) {
        if (glm::length(gate.target-gate.eye)<1 || gate.eye.y<terrain.at(gate.eye.x,gate.eye.z)+1.7f) return 35;
    }
    for (const char* index:{"assets/campus-qiaoyuan-dorms.tsv","assets/campus-south-dorms.tsv"}) {
        const std::vector<ModelLayerSpec> layers=readModelLayerSpecs(index);
        std::vector<std::string> ids;
        for (const ModelLayerSpec& layer:layers) {
            if (std::find(ids.begin(),ids.end(),layer.id)==ids.end()) ids.push_back(layer.id);
            if (readMesh("assets/"+layer.mesh).empty()) return 38;
            if (layer.texture!="-" && readPPM("assets/"+layer.texture).width<16) return 38;
        }
        if (ids.size()!=(std::string(index).find("qiaoyuan")!=std::string::npos ? 5u : 6u)) return 38;
    }
    const std::vector<PlaceRecord> places=readPlaces();
    if (places.size()<80) return 36;
    for (const char* id:{"dujuan","haibin","qiaoxiang","zhiteng","shop-seven","gate-liye","gate-zhiyuan"}) {
        bool found=false;for (const PlaceRecord& place:places) if (place.id==id) found=true;
        if (!found) return 37;
    }
    for (int i=0;i<=8;++i) {
        ShuttlePose pose=shuttleRoute.pose(shuttleRoute.length()*i/8.0f,terrain);
        if (!std::isfinite(pose.position.x) || !std::isfinite(pose.position.y) || !std::isfinite(pose.position.z) ||
            !std::isfinite(pose.yaw) || !std::isfinite(pose.pitch) || !std::isfinite(pose.roll) ||
            std::abs(pose.position.y-terrain.at(pose.position.x,pose.position.z)-.035f)>.5f ||
            std::abs(glm::length(pose.tangent)-1.0f)>.01f ||
            std::abs(pose.pitch)>45.0f || std::abs(pose.roll)>45.0f) return 17;
    }
    WalkSurfaces walking;
    float crossingGround=terrain.at(409.4f,138.0f);
    float walkingGround=walking.at(409.4f,138.0f,crossingGround,crossingGround);
    float walkingLower=walking.at(409.4f,138.0f,13.0f,crossingGround);
    float walkingUpper=walking.at(409.4f,138.0f,17.0f,crossingGround);
    if (std::abs(walkingGround-crossingGround)>.05f || walkingLower-crossingGround<8.0f ||
        walkingUpper-walkingLower<3.0f) return 14;
    // 从下层桥板横向进入平台，再走到斋区步道，双向检查相机能拾取每一级。
    const glm::vec2 portalRoute[]={{302.164f,-63.200f},{296.156f,-58.744f},
                                   {288.698f,-56.709f},{282.978f,-49.626f}};
    for (bool reverse:{false,true}) {
        float foot = reverse ? 12.232f : 11.182f;
        for (int leg=0;leg<3;++leg) {
            const glm::vec2 a=portalRoute[reverse ? 3-leg : leg];
            const glm::vec2 b=portalRoute[reverse ? 2-leg : leg+1];
            const int samples=static_cast<int>(std::ceil(glm::length(b-a)*10));
            for (int i=0;i<=samples;++i) {
                const glm::vec2 p=glm::mix(a,b,static_cast<float>(i)/samples);
                const float next=walking.at(p.x,p.y,foot,terrain.at(p.x,p.y));
                if (std::abs(next-foot)>.33f) return 40;
                foot=next;
            }
        }
        if (std::abs(foot-(reverse ? 11.182f : 12.232f))>.07f) return 40;
    }
    const float spineGround=terrain.at(351.0f,413.3f);
    const float spineLower=walking.at(351.0f,413.3f,spineGround,spineGround);
    const float spineUpper=walking.at(351.0f,413.3f,7.15f,spineGround);
    if (std::abs(spineLower-spineGround-.06f)>.01f || spineUpper-spineLower<3.7f) return 39;
    float slopeLow=terrain.at(-149.7f,167.5f), slopeHigh=terrain.at(-151.036f,169.5f);
    if (slopeHigh-slopeLow<.3f ||
        std::abs(walking.at(-151.036f,169.5f,slopeLow,slopeHigh)-slopeHigh)>.05f ||
        std::abs(walking.at(-149.7f,167.5f,slopeHigh,slopeLow)-slopeLow)>.05f) return 15;
    // 贴地步行应拾取新增三维台阶的踏面，而不是停留在下方的地形上。
    float stairGround=terrain.at(-246.98f,-7.0f);
    float stairLevel=walking.at(-246.98f,-7.0f,stairGround,stairGround);
    if (stairLevel-stairGround<.035f || stairLevel-stairGround>.55f) return 16;
    float kaifengGround=terrain.at(-574.58f,501.497f);
    float kaifengStep=walking.at(-574.58f,501.497f,kaifengGround,kaifengGround);
    if (kaifengStep-kaifengGround<.30f || kaifengStep-kaifengGround>.80f) return 25;
    resetView(state,2);
    if (glm::length(cameraDirection(state)) < .99f || state.position.y < terrain.at(state.position.x,state.position.z)) return 7;
    if (readMesh("assets/campus-terrain.mesh").empty() || readMesh("assets/campus-water.mesh").empty()) return 8;
    State moving; moving.yaw=-90; moving.position=glm::vec3(0,10,0);
    moveCamera(moving,5,true,false,false,false,false,true);
    if (glm::length(moving.position-glm::vec3(0,15,-5))>.001f) return 9;
    const char* detailedMeshes[] = {"campus-north-city-ground.mesh", "campus-water-bank.mesh", "campus-bridge.mesh", "campus-bridge-roof.mesh",
        "campus-bridge-support.mesh", "campus-stadium-canopy.mesh", "campus-archive-seal.mesh",
        "campus-stadium-surface.mesh", "campus-stadium-goals.mesh",
        "campus-stands-orange.mesh", "campus-stands-yellow.mesh", "campus-stands-base.mesh", "campus-stadium-lamps.mesh",
        "campus-wall-teng.mesh", "campus-wall-perforated.mesh", "campus-zhai-stone.mesh", "campus-zhai-paving.mesh", "campus-basketball.mesh", "campus-tennis.mesh",
        "campus-sports-netting.mesh", "campus-basketball-boards.mesh", "campus-basketball-rims.mesh",
        "campus-wall-fortress.mesh", "campus-wall-activity.mesh", "campus-activity-foundation.mesh", "campus-teachers-foundation.mesh", "campus-northsports-foundation.mesh", "campus-southdorm-foundation.mesh", "campus-windzhai-foundation.mesh", "campus-huiwenroad-foundation.mesh", "campus-facultyroad-foundation.mesh", "campus-stone-plaza.mesh", "campus-south-pool.mesh", "campus-stone-canopies.mesh",
        "campus-sundial-face.mesh", "campus-sundial-stone.mesh",
        "campus-alumni-garden.mesh", "campus-wall-huiwen.mesh", "campus-huiwen-detail.mesh",
        "campus-huiwen-terrace.mesh", "campus-huiwen-red.mesh", "campus-huiwen-steps.mesh",
        "campus-zhounan-lower.mesh", "campus-zhounan-truss.mesh", "campus-zhaonan-glass.mesh",
        "campus-zhounan-yellow.mesh", "campus-zhounan-pots.mesh", "campus-zhounan-plants.mesh", "campus-zhounan-ceiling.mesh",
        "campus-zhounan-zhai-treads.mesh", "campus-zhounan-zhai-walls.mesh",
        "campus-huixing-steps.mesh", "campus-huixing-entry-paving.mesh", "campus-huixing-hedges.mesh", "campus-wall-huiyan.mesh",
        "campus-north-library-forecourt.mesh", "campus-north-library-entry-drain.mesh",
        "campus-zhiyi-shell.mesh", "campus-zhiyi-skywalk.mesh", "campus-zhiyi-skywalk-rails.mesh",
        "campus-zhizhen-shell.mesh", "campus-zhizhen-glass.mesh", "campus-zhizhen-side.mesh",
        "campus-zhizhen-frame.mesh", "campus-zhizhen-podium.mesh", "campus-studio-shell.mesh",
        "campus-zhizhi-shell.mesh", "campus-zhizhi-glass.mesh", "campus-zhizhi-frame.mesh",
        "campus-l4-glass.mesh", "campus-l4-frame.mesh", "campus-l4-garden.mesh", "campus-l4-equipment.mesh",
        "campus-zhigong-shell.mesh", "campus-zhigong-glass.mesh", "campus-zhigong-dark.mesh",
        "campus-zhigong-perforated.mesh", "campus-zhigong-louvers.mesh", "campus-zhigong-rails.mesh",
        "campus-zhigong-steps.mesh", "campus-zhigong-sign.mesh", "campus-road-surface.mesh", "campus-road-markings.mesh", "campus-road-curbs.mesh", "campus-dujuan-trail.mesh", "campus-dujuan-boardwalk.mesh", "campus-canteen-glass.mesh", "campus-canteen-frame.mesh",
        "campus-network-sidewalk.mesh", "campus-network-paths.mesh", "campus-network-shrubs.mesh", "campus-network-stairs.mesh",
        "campus-lide-walk.mesh", "campus-lide-walk-edge.mesh",
        "campus-lide-corridor-paving.mesh", "campus-lide-corridor-lawn.mesh", "campus-lide-corridor-bed.mesh",
        "campus-lide-corridor-curbs.mesh", "campus-lide-corridor-leaves.mesh",
        "campus-network-verges.mesh", "campus-network-verge-grass.mesh", "campus-network-lamps.mesh", "campus-network-lamp-heads.mesh",
        "campus-wenshan-ancient-stone.mesh", "campus-wenshan-ancient-stone-planting.mesh",
        "campus-wenshan-swan-adult.mesh", "campus-wenshan-swan-feather.mesh", "campus-wenshan-swan-bill.mesh",
        "campus-wenshan-swan-bill-tip.mesh", "campus-wenshan-swan-adult-eye.mesh", "campus-wenshan-swan-chick.mesh", "campus-wenshan-swan-chick-wing.mesh",
        "campus-wenshan-swan-chick-bill.mesh", "campus-wenshan-swan-chick-eye.mesh", "campus-wenshan-swan-wake.mesh",
        "campus-kaifeng-shell.mesh", "campus-kaifeng-roof.mesh", "campus-kaifeng-windows.mesh", "campus-kaifeng-yellow.mesh", "campus-kaifeng-red.mesh",
        "campus-kaifeng-frame.mesh", "campus-kaifeng-rail.mesh", "campus-kaifeng-stairs.mesh", "campus-kaifeng-apron.mesh", "campus-kaifeng-interior.mesh",
        "campus-kaifeng-furniture.mesh", "campus-kaifeng-door-glass.mesh", "campus-kaifeng-door-frame.mesh",
        "campus-shuttle-body.mesh", "campus-shuttle-metal.mesh", "campus-shuttle-interior.mesh", "campus-shuttle-seats.mesh",
        "campus-shuttle-glass.mesh", "campus-shuttle-lamps.mesh", "campus-shuttle-sign.mesh",
        "campus-wall-xiyuan.mesh", "campus-xiyuan-frame.mesh", "campus-xiyuan-railing.mesh",
        "campus-qiaoyuan-garden-walk.mesh", "campus-qiaoyuan-garden-brick.mesh", "campus-qiaoyuan-garden-frame.mesh", "campus-qiaoyuan-garden-words.mesh",
        "campus-xiyuan-shops-glass.mesh", "campus-xiyuan-shops-signs.mesh", "campus-xiyuan-shops-paving.mesh",
        "campus-xiyuan-shops-membrane.mesh", "campus-xiyuan-shops-awning-frame.mesh", "campus-xiyuan-shops-manner-wall.mesh",
        "campus-xiyuan-shops-opposite-paving.mesh", "campus-xiyuan-shops-plant-bed.mesh", "campus-xiyuan-shops-plant-leaves.mesh",
        "campus-canteen-roof.mesh", "campus-canteen-sign.mesh", "campus-zhigong-cars-light.mesh",
        "campus-zhigong-cars-dark.mesh", "campus-zhigong-cars-glass.mesh", "campus-zhigong-cars-wheels.mesh", "campus-zhigong-chargers.mesh",
        "campus-studio-sign.mesh", "campus-zhili-glass.mesh", "campus-zhili-frame.mesh", "campus-zhili-side.mesh",
        "campus-zhili-a-shell.mesh", "campus-zhili-a-glass.mesh", "campus-zhili-a-frame.mesh", "campus-zhili-a-sign.mesh",
        "campus-zhili-high-walkways.mesh", "campus-zhili-high-walkway-rails.mesh",
        "campus-zhili-crown.mesh", "campus-zhili-crown-glass.mesh", "campus-zhili-crown-frame.mesh",
        "campus-huicui-shell.mesh", "campus-huicui-glass.mesh", "campus-huicui-upper.mesh",
        "campus-huicui-stage.mesh", "campus-huicui-frames.mesh", "campus-huicui-skylights.mesh",
        "campus-huizi-shell.mesh", "campus-huizi-ground.mesh", "campus-huizi-canopy.mesh", "campus-huizi-paving.mesh",
        "campus-huizi-roof.mesh", "campus-huizi-equipment.mesh",
        "campus-huiyuan-shell.mesh", "campus-huiyuan-ground.mesh", "campus-huiyuan-sign.mesh",
        "campus-huiyuan-motto.mesh", "campus-huiyuan-paving.mesh", "campus-huiyuan-planting.mesh", "campus-huiyuan-entry-roof.mesh",
        "campus-yanhui-roof.mesh", "campus-yanhui-under.mesh", "campus-yanhui-steel.mesh",
        "campus-yanhui-stone.mesh", "campus-yanhui-floor.mesh", "campus-yanhui-seats.mesh", "campus-yanhui-seat-detail.mesh",
        "campus-yanhui-stage.mesh", "campus-yanhui-screen.mesh", "campus-yanhui-steps.mesh", "campus-yanhui-seams.mesh",
        "campus-yanhui-pine-trunks.mesh", "campus-yanhui-pine-crowns.mesh",
        "campus-time-paving.mesh", "campus-time-curb.mesh", "campus-time-hedges.mesh", "campus-time-hedge-leaves.mesh",
        "campus-yuanping-shell.mesh", "campus-yuanping-base.mesh", "campus-yuanping-foundation.mesh", "campus-yuanping-roof.mesh",
        "campus-yuanping-truss.mesh", "campus-yuanping-relief.mesh", "campus-yuanping-seal.mesh",
        "campus-yuanping-glass.mesh", "campus-yuanping-steps.mesh", "campus-yuanping-name.mesh", "campus-yuanping-garden.mesh", "campus-beixia-shell.mesh",
        "campus-beixia-roof.mesh", "campus-beixia-frame.mesh", "campus-beixia-seats.mesh",
        "campus-beixia-deck.mesh", "campus-beixia-lanes.mesh", "campus-beixia-practice.mesh", "campus-beixia-coping.mesh", "campus-beixia-under.mesh",
        "campus-golf-floor.mesh", "campus-golf-roof.mesh", "campus-golf-frame.mesh", "campus-golf-mats.mesh", "campus-golf-signs.mesh"};
    for (size_t i=0;i<sizeof(detailedMeshes)/sizeof(detailedMeshes[0]);++i)
        if (readMesh(std::string("assets/")+detailedMeshes[i]).empty()) return 10;
    readMesh("assets/campus-annotated-shrubs.mesh",true);
    if (readPPM("assets/zhounan-zhai-tile.ppm").width!=256) return 40;
    if (readPPM("assets/studio-sign.ppm").width < 16 || readPPM("assets/gate-address.ppm").width < 16 ||
        readPPM("assets/yuanping-relief.ppm").width < 16 || readPPM("assets/yuanping-name.ppm").width < 16 ||
        readPPM("assets/huizi-roof.ppm").width < 16 || readPPM("assets/huizi-equipment.ppm").width < 16 ||
        readPPM("assets/facade-huiyan.ppm").width < 16 || readPPM("assets/stadium-seat.ppm").width < 16 ||
        readPPM("assets/stadium-surface.ppm").width < 16 ||
        readPPM("assets/zhiyuan-sign-base.ppm").width < 16) return 10;
    campus::Input words("assets/zhiyuan-sign-words.rgba",std::ios::binary|std::ios::ate);
    if (!words || words.tellg() != std::streamoff(8+1024*256*4)) return 10;
    for (int view=7;view<=LAST_CAMPUS_VIEW;++view) {
        resetView(state,view);
        if (state.position.y < terrain.at(state.position.x,state.position.z) || glm::length(cameraDirection(state)) < .99f) return 11;
    }
    // 中央塔框架应从主体屋顶延伸到设计院给出的 95 米高度。
    std::vector<Vertex> towerFrame=huixingFrameGeometry();
    float low=1000.0f,high=-1000.0f;
    for (size_t i=0;i<towerFrame.size();++i) {
        low=std::min(low,towerFrame[i].p.y);
        high=std::max(high,towerFrame[i].p.y);
    }
    if (towerFrame.size()<1000 || std::abs(low-72.5f)>.1f || std::abs(high-95.0f)>.1f) return 12;
    const Image sidewalkTexture=readPPM("assets/campus-sidewalk.ppm");
    if (sidewalkTexture.width!=sidewalkTexture.height ||
        (sidewalkTexture.width!=256 && sidewalkTexture.width!=512)) return 13;
    if (readPPM("assets/kaifeng-tiles.ppm").width != 256 || readPPM("assets/wenshan-swan-feathers.ppm").width != 512 || readPPM("assets/wenshan-ancient-stone.ppm").width != 2048 || readPPM("assets/shuttle-sign.ppm").width != 512 || readPPM("assets/xiyuan-shop-signs.ppm").width != 1024 || readPPM("assets/facade-xiyuan.ppm").width != 256 ||
        readPPM("assets/campus-asphalt.ppm").width != 256 || readPPM("assets/dujuan-boardwalk.ppm").width != 256 || readPPM("assets/canteen-sign.ppm").width != 512 ||
        readPPM("assets/facade-huixing.ppm").width != 512 ||
        readPPM("assets/facade-huixing-core.ppm").width != 256) return 13;
    // 可选独立资产也纳入课程程序自检；缺包仍使用旧门，损坏包必须失败。
    std::unique_ptr<CampusAsset> independentGate=CampusAsset::loadOptional("assets/modeling/lide-gate");
    if (independentGate) independentGate->report(0.0f);
    std::cout << "Self-test passed: hierarchy, object controls, campus data, free camera.\n";
    return 0;
}
