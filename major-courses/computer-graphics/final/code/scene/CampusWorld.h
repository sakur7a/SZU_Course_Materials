#pragma once
// 将各片区放置在同一世界坐标系中，区分不透明和透明通道。
void drawAvatar(Renderer& r,const State& s) {
    if (!s.avatar || !r.avatarPose) return;
    const glm::mat4 actor=turned(moved(glm::mat4(1),s.position.x,s.position.y-AvatarMotion::eyeHeight(),s.position.z),
                                 90.0f-s.avatarYaw,0,1,0);
    r.draw(*r.avatarPose,actor,AVATAR_PALETTE,glm::vec3(1));
}

void world(Renderer& r,const State& s,bool includeMoving=true) {
    glm::mat4 root(1.0f);
    // 地形、道路、水系和建筑轮廓由开放地图与高程快照生成。
    r.draw(r.terrain,root,CAMPUS_GROUND,glm::vec3(1),{1,1},MAPPED_GROUND);
    r.draw(r.northCityGround,root,NORTH_CITY_GROUND,glm::vec3(1));
    // 细分道路与标线贴合真实地形三角面；低路缘沿路网外轮廓连续。
    r.draw(r.roadSurface,root,CAMPUS_ASPHALT,glm::vec3(1),{1,1},INTERNAL_ASPHALT);
    if (!r.depthPass && zhichengRoadInstalled()) {
        // 局部校外路面在远端淡回地图底图，校门接口处保持实铺。
        r.draw(r.zhichengVerge,root,CAMPUS_GROUND,glm::vec3(1),{1,1},MAPPED_GROUND);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        r.draw(r.zhichengRoad,root,CAMPUS_ASPHALT,glm::vec3(1),{1,1},GATE_ROAD_FINISH);
        // 透明过渡使用两端的 Z 坐标，砖纹继续取顺路的模型 UV。
        r.draw(r.zhichengSidewalk,root,CAMPUS_SIDEWALK,{.97f,.96f,.92f},{584,711},GATE_WALKWAY_FINISH);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(-1.0f,-1.0f);
        r.draw(r.zhichengMarkings,root,WHITE,{.92f,.93f,.88f},{1,1},GATE_PAINT_FINISH);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glDisable(GL_BLEND);
    }
    if (!r.depthPass) {
        // 贴面标线用小幅深度偏移稳定远景，油漆不参与投影几何。
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(-1.0f,-1.0f);
        r.roadPaint.draw(r.scene,false,root);
        glDisable(GL_POLYGON_OFFSET_FILL);
    }
    r.draw(r.roadCurbs,root,CONCRETE,{.88f,.89f,.85f},{1,1},CURB_FINISH);
    // 人行道、地图步道和绿化分别是可独立维护的资源层，随地形起伏。
    r.draw(r.networkSidewalk,root,CAMPUS_SIDEWALK,glm::vec3(1),{1,1},WALKWAY_FINISH);
    if (roadDetailInstalled()) {
        r.draw(r.crossingAprons,root,CAMPUS_SIDEWALK,{.91f,.91f,.88f},{1,1},WALKWAY_FINISH);
        r.draw(r.crossingWarning,root,CONCRETE,{.81f,.68f,.38f},{1,1},WALKWAY_FINISH);
        r.draw(r.crossingDomes,root,WHITE,{.71f,.53f,.245f},{1,1},WALKWAY_FINISH);
    }
    r.draw(r.networkPaths,root,PAVING,{.97f,.96f,.92f},{1,1},WALKWAY_FINISH);
    // 立德门的砖面与边带使用独立网格，线位依据照片与门岗近似调整。
    r.draw(r.lideWalk,root,QIAOYUAN_BRICK,glm::vec3(1),{1,1},WALKWAY_FINISH);
    r.draw(r.lideWalkEdge,root,CONCRETE,{.84f,.83f,.78f},{1,1},WALKWAY_FINISH);
    // 航拍校准的草坪和步道分别贴地，Blender 导出的路缘与绿篱保留独立材质。
    r.draw(r.corridorPaving,root,CAMPUS_SIDEWALK,{1.0f,1.0f,.98f},{1,1},WALKWAY_FINISH);
    r.draw(r.corridorLawn,root,GRASS,{1.07f,1.12f,.94f},{1,1},LAWN_FINISH);
    if (!r.depthPass && !r.reflectionPass && r.corridorBlades.withinDrawDistance(s.position))
        r.draw(r.corridorBlades.mesh,root,WHITE,glm::vec3(1),{1,1},GRASS_BLADE);
    r.draw(r.corridorBed,root,GRASS,{.54f,.60f,.39f},{1,1},LAWN_FINISH);
    r.draw(r.corridorCurbs,root,CONCRETE,{.86f,.85f,.80f},{1,1},WALKWAY_FINISH);
    r.draw(r.corridorLeaves,root,TREE_CLUSTER,{.74f,.91f,.68f},glm::vec2(1),2);
    // 时光广场砖面单独建模，遮挡旧底图中越过广场的道路纹理。
    r.draw(r.timePaving,root,CAMPUS_SIDEWALK,{1.0f,1.0f,.98f},{1,1},WALKWAY_FINISH);
    // 路侧草带、矮草和灯具分层绘制，位置按可用空间近似而非实地测量。
    r.draw(r.networkVerges,root,GRASS,{.72f,.82f,.64f},{1,1},LAWN_FINISH);
    r.draw(r.networkVergeGrass,root,WHITE,{.36f,.59f,.25f});
    // 向下投影的局部光源位于灯罩内，不让自身的灯杆遮住整个光斑。
    if(!r.lampDepthPass){
        r.draw(r.siteLightPole,root,WHITE,{.36f,.38f,.36f},{1,1},ANODIZED_FRAME);
        r.draw(r.siteLightHead,root,WHITE,{.94f,.92f,.79f},{1,1},LUMINAIRE);
        r.draw(r.networkLamps,root,WHITE,{.69f,.73f,.70f});
        r.draw(r.networkLampHeads,root,WHITE,{.86f,.85f,.76f},{1,1},LUMINAIRE);
    }
    r.draw(r.networkShrubs,root,TREE_CLUSTER,{.78f,.88f,.67f},glm::vec2(1),2);
    r.draw(r.annotatedShrubs,root,TREE_CLUSTER,{.78f,.94f,.76f});
    r.draw(r.networkStairs,root,PAVING,{.95f,.94f,.90f},{1,1},WALKWAY_FINISH);
    r.draw(r.dujuanTrail,root,PAVING,{.89f,.87f,.81f},{1,1},WALKWAY_FINISH);
    r.draw(r.dujuanBoardwalk,root,DUJUAN_BOARDWALK,{1,1,1});
    // 乔相阁前的园路、校巴造型与西苑街面均随局部坡地生成。
    r.draw(r.gardenBrick,root,QIAOYUAN_BRICK,glm::vec3(1));
    r.draw(r.gardenWalk,root,QIAOYUAN_GARDEN_WALK,glm::vec3(1),{1,1},WALKWAY_FINISH);
    r.draw(r.gardenMulch,root,WHITE,{.43f,.34f,.25f});
    r.draw(r.gardenFrame,root,WHITE,{.56f,.80f,.78f});
    r.draw(r.gardenWords,root,QIAOYUAN_GARDEN_WORDS,glm::vec3(1));
    r.draw(r.gardenWood,root,WHITE,{.47f,.32f,.21f},{1,1},HARDWOOD);
    r.draw(r.gardenWoodTops,root,WHITE,{.68f,.51f,.35f},{1,1},HARDWOOD);
    r.draw(r.gardenPlants,root,WHITE,{.29f,.49f,.26f});
    r.draw(r.gardenPlantsLight,root,WHITE,{.48f,.65f,.32f});
    r.draw(r.gardenStones,root,STONE,{.87f,.84f,.76f});
    r.draw(r.shopPaving,root,XIYUAN_PAVING,glm::vec3(1));
    r.draw(r.shopOppositePaving,root,PAVING,{.91f,.91f,.88f});
    r.draw(r.shopRedPaving,root,QIAOYUAN_BRICK,{1.05f,.86f,.83f});
    r.draw(r.shopPlantBed,root,WHITE,{.32f,.29f,.22f});
    r.draw(r.shopPlantLeaves,root,WHITE,{.34f,.59f,.27f});
    if (!r.depthPass && !r.reflectionPass) {
        // 湖面本身做异步遮挡查询。坡后无水面可见时省去下一帧的镜像绘制。
        const bool query=r.campusWater.beginVisibilityQuery();
        r.draw(r.campusWater.mesh,root,WATER,glm::vec3(1),{1,1},LAKE_FINISH);
        if (query) r.campusWater.endVisibilityQuery();
    }
    if (includeMoving) wenshanSwans(r,root,s);
    if (includeMoving) {drawAvatar(r,s);r.students.draw(r);}
    r.draw(r.waterBank,root,STONE,{.87f,.88f,.82f},{1,1},SHORE_FINISH);
    r.draw(r.wenshanTerraces,root,STONE,{.94f,.95f,.91f},{1,1},WALKWAY_FINISH);
    r.draw(r.wenshanPaving,root,STONE,{.65f,.67f,.63f},{1,1},WALKWAY_FINISH);
    r.draw(r.wenshanAncientStone,root,WENSHAN_ANCIENT_STONE,glm::vec3(1));
    r.draw(r.wenshanAncientStonePlanting,root,TREE_CLUSTER,{.78f,.94f,.76f});
    kaifengCanteen(r,root,s,includeMoving);
    // 师范楼与北夏馆旁临坡基础为独立网格，按地形近似接地。
    r.draw(r.teachersFoundation,root,CONCRETE,{.69f,.70f,.67f});
    r.draw(r.northsportsFoundation,root,CONCRETE,{.69f,.70f,.67f});
    r.draw(r.southdormFoundation,root,CONCRETE,{.69f,.70f,.67f});
    r.draw(r.windzhaiFoundation,root,CONCRETE,{.69f,.70f,.67f});
    if (!r.buildings.huiwenAsset) r.draw(r.huiwenroadFoundation,root,CONCRETE,{.69f,.70f,.67f});
    r.draw(r.facultyroadFoundation,root,CONCRETE,{.69f,.70f,.67f});
    r.draw(r.wallCream,root,FACADE_CREAM,glm::vec3(1));
    if (r.buildings.huideAsset)
        r.buildings.huideAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.huideAsset->maximumAngle(),
                          nullptr,false,{"stairs","court"});
    r.draw(r.wallRed,root,FACADE_RED,glm::vec3(1));
    r.streetLayer.draw(r.depthPass?r.depth:r.scene,r.depthPass,r.widePass,r.lampDepthPass);
    if (r.buildings.xiyuanAsset) {
        r.buildings.xiyuanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                            "shop_glass",false,{"shop_paving"});
    } else {
        r.draw(r.xiyuanWall,root,XIYUAN_FACADE,glm::vec3(1));
        r.draw(r.xiyuanFrame,root,WHITE,{.96f,.95f,.90f});
        r.draw(r.xiyuanRailing,root,WHITE,{.36f,.39f,.37f});
        r.draw(r.shopMembrane,root,WHITE,{.92f,.91f,.84f});
        r.draw(r.shopAwningFrame,root,WHITE,{.95f,.95f,.91f});
    }
    r.draw(r.shopShell,root,CONCRETE,{.90f,.84f,.72f});
    r.draw(r.shopRoof,root,CONCRETE,{.86f,.86f,.82f});
    r.draw(r.shopMannerWall,root,MANNER_WALL,glm::vec3(1));
    r.draw(r.shopGlass,root,XIYUAN_WINDOW,glm::vec3(1),{1,1},SHOP_DISPLAY);
    r.draw(r.shopBaseDark,root,WHITE,{.24f,.25f,.23f});
    r.draw(r.shopBaseBrick,root,QIAOYUAN_BRICK,glm::vec3(1));
    r.draw(r.shopFrames,root,WHITE,{.36f,.38f,.36f},{1,1},ANODIZED_FRAME);
    r.draw(r.shopCanopy,root,WHITE,{.88f,.88f,.82f});
    r.draw(r.shopSigns,root,XIYUAN_SIGNS,glm::vec3(1),{1,1},SHOP_SIGN);
    r.draw(r.shopBicycle,root,WHITE,{.20f,.23f,.22f});
    if (r.buildings.huiyanAsset)
        r.buildings.huiyanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                           nullptr,false,{"forecourt_pavers","stone"});
    else
        r.draw(r.wallHuiyan,root,FACADE_HUIYAN,glm::vec3(1));
    r.draw(r.wallCity,root,FACADE_CITY,glm::vec3(1),{1,1},CITY_ENVELOPE);
    // 同一套湖岸物体同时进入主相机、镜像和阴影。远景外壳不覆盖校内通道。
    {
        auto& lake=r.lakeVista;
        if(!r.depthPass && lake.detailed){
            r.draw(lake.apartments,root,WHITE,{1,1,1},{1,1},LAKE_TOWER);
            r.draw(lake.glazing,root,WHITE,{1,1,1},{1,1},LAKE_TOWER);
        }
        if(!r.lampDepthPass)r.draw(lake.posts,root,WHITE,{1,1,1},{1,1},LAKE_FIXTURE);
        if(!r.depthPass)r.draw(lake.bulbs,root,WHITE,{1,1,1},{1,1},LAKE_BULB);
        r.draw(lake.trunks,root,TREE_BARK,{.66f,.64f,.58f},{1,1},LAKE_WOOD);
        r.draw(lake.twigs,root,TREE_BARK,{.56f,.54f,.47f},{1,1},LAKE_WOOD);
        r.draw(lake.leaves,root,TREE_CLUSTER,{.86f,.92f,.68f},{1,1},LAKE_LEAF);
        r.draw(lake.reeds,root,WHITE,{.43f,.52f,.23f},{1,1},LAKE_GRASS);
    }
    r.draw(r.wallStrip,root,FACADE_STRIP,glm::vec3(1));
    // 汇紫楼底层的柱廊和退后的暗色界面是独立几何，不只是立面贴图。
    if (r.buildings.huiziAsset) {
        r.buildings.huiziAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    } else {
        r.draw(r.huiziShell,root,WHITE,{1.01f,1.01f,.98f},{1,1},4);
        r.draw(r.huiziGround,root,FACADE_ATRIUM,{.48f,.50f,.49f});
        r.draw(r.huiziCanopy,root,FACADE_ATRIUM,{.62f,.72f,.78f});
        r.draw(r.huiziPaving,root,CONCRETE,{1.0f,.99f,.94f});
        r.draw(r.huiziRoof,root,HUIZI_ROOF,glm::vec3(1));
        r.draw(r.huiziEquipment,root,HUIZI_EQUIPMENT,glm::vec3(1));
    }
    // 汇元楼的石质门廊、校名和穿行开口对照照片和地图人行线近似。
    if (r.buildings.huiyuanAsset) {
        r.buildings.huiyuanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    } else {
        r.draw(r.huiyuanShell,root,CONCRETE,{1.0f,1.0f,.98f});
        r.draw(r.huiyuanGround,root,FACADE_ATRIUM,{.48f,.50f,.49f});
        r.draw(r.huiyuanSign,root,HUIYUAN_SIGN,glm::vec3(1));
        r.draw(r.huiyuanMotto,root,HUIYUAN_MOTTO,glm::vec3(1));
        r.draw(r.huiyuanPaving,root,CONCRETE,{1.0f,.99f,.95f});
        r.draw(r.huiyuanPlanting,root,GRASS,{.82f,1.0f,.75f});
        r.draw(r.huiyuanEntryRoof,root,WHITE,{.56f,.24f,.20f});
    }
    // 演会中心沿用校园定位，按 Blender 构件绘制屋架、橙色观众席及舞台。
    if (r.buildings.yanhuiAsset) {
        r.buildings.yanhuiAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                            nullptr,false,{"weathered_stone","warm_gray_concrete","entry_step_stone"});
    } else {
        r.draw(r.yanhuiRoof,root,WHITE,{.97f,.98f,.95f});
        r.draw(r.yanhuiSeams,root,WHITE,{.49f,.50f,.47f});
        r.draw(r.yanhuiUnder,root,WHITE,{.36f,.36f,.34f});
        r.draw(r.yanhuiSteel,root,WHITE,{.46f,.13f,.11f});
        r.draw(r.yanhuiStone,root,STONE,{.86f,.84f,.79f});
        r.draw(r.yanhuiFloor,root,CONCRETE,{.90f,.90f,.85f});
        r.draw(r.yanhuiSeats,root,WHITE,{1.05f,.34f,.04f},{1,1},4);
        r.draw(r.yanhuiSeatDetail,root,WHITE,{1.30f,.57f,.07f},{1,1},4);
        r.draw(r.yanhuiStage,root,WHITE,{.72f,.47f,.25f});
        r.draw(r.yanhuiScreen,root,WHITE,{.80f,.82f,.86f});
        r.draw(r.yanhuiSteps,root,STONE,{.94f,.92f,.86f});
    }
    r.draw(r.yanhuiPineTrunks,root,STONE,{.44f,.37f,.26f});
    r.draw(r.yanhuiPineCrowns,root,WHITE,{.18f,.31f,.13f},{1,1},2);
    // 汇文楼根据航拍和入口照片区分格窗、悬跨门洞、红墙与半圆退台。
    if (r.buildings.huiwenAsset) {
        r.buildings.huiwenAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                           nullptr,false,{"paving"});
    } else {
        r.draw(r.wallHuiwen,root,FACADE_HUIWEN,glm::vec3(1));
        r.draw(r.huiwenDetail,root,CONCRETE,{.94f,.94f,.90f});
        r.draw(r.huiwenTerrace,root,WHITE,{.55f,.46f,.35f});
        r.draw(r.huiwenRed,root,FACADE_HUIWEN_RED,glm::vec3(1));
        r.draw(r.huiwenSteps,root,STONE,{.88f,.88f,.83f});
    }
    r.draw(r.wallPerforated,root,FACADE_PERFORATED,glm::vec3(1));
    // 致艺楼厚墙、内凹窗和设备格栅分材质绘制，使窗洞受光照影响。
    if (!southCampusInstalled()) r.draw(r.zhiyiShell,root,WHITE,{1.10f,1.10f,1.07f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiyiGlass,root,FACADE_ATRIUM,{.80f,.88f,.87f});
    if (!southCampusInstalled()) r.draw(r.zhiyiVents,root,FACADE_ZHIYI_VENT,{1.10f,1.10f,1.07f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiyiRails,root,WHITE,{.48f,.52f,.51f});
    if (!southCampusInstalled()) r.draw(r.zhiyiPodium,root,FACADE_ZHIYI_PODIUM,{1.10f,1.10f,1.07f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiyiSkywalk,root,WHITE,{1.08f,1.08f,1.04f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiyiSkyRails,root,WHITE,{.45f,.48f,.46f});
    // 致真楼采用真正内凹的窗洞、白色立体格架与深灰短侧，演播厅单独绘制。
    if (!southCampusInstalled()) r.draw(r.zhizhenShell,root,WHITE,{1.05f,1.05f,1.03f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhizhenGlass,root,FACADE_ATRIUM,{.78f,.84f,.83f});
    if (!southCampusInstalled()) r.draw(r.zhizhenSide,root,WHITE,{.55f,.56f,.55f});
    if (!southCampusInstalled()) r.draw(r.zhizhenFrame,root,WHITE,{1.10f,1.10f,1.07f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhizhenPodium,root,FACADE_ATRIUM,{.80f,.84f,.83f});
    // 致知楼白色窗格及 L4 深色横窗和屋顶绿化按航拍近似。
    if (!southCampusInstalled()) r.draw(r.zhizhiShell,root,WHITE,{1.04f,1.04f,1.01f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhizhiGlass,root,GLASS,{.85f,.94f,.94f});
    if (!southCampusInstalled()) r.draw(r.zhizhiFrame,root,WHITE,{1.03f,1.03f,1.0f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.l4Glass,root,GLASS,{.40f,.47f,.48f});
    if (!southCampusInstalled()) r.draw(r.l4Frame,root,WHITE,{.68f,.71f,.68f});
    if (!southCampusInstalled()) r.draw(r.l4Garden,root,GRASS,{.70f,.81f,.56f});
    if (!southCampusInstalled()) r.draw(r.l4Equipment,root,CONCRETE,{.84f,.85f,.80f});
    // 致工楼门廊、内凹窗与停车场均参考校方照片和地图重建。
    if (!southCampusInstalled()) r.draw(r.zhigongShell,root,WHITE,{1.04f,1.04f,1.01f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhigongGlass,root,GLASS,{.76f,.86f,.85f});
    if (!southCampusInstalled()) r.draw(r.zhigongDark,root,WHITE,{.47f,.51f,.50f});
    if (!southCampusInstalled()) r.draw(r.zhigongPerforated,root,FACADE_ZHIYI_VENT,{1,1,1},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhigongLouvers,root,ZHIGONG_LOUVER,{1,1,1});
    if (!southCampusInstalled()) r.draw(r.zhigongRails,root,WHITE,{.46f,.49f,.48f});
    if (!southCampusInstalled()) r.draw(r.zhigongSteps,root,CONCRETE,{.92f,.92f,.89f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhigongSign,root,ZHIGONG_SIGN,{1,1,1},{1,1},4);
    r.draw(r.zhigongCarsLight,root,WHITE,{.92f,.93f,.91f});
    r.draw(r.zhigongCarsDark,root,WHITE,{.40f,.44f,.46f});
    r.draw(r.zhigongCarsGlass,root,GLASS,{.56f,.66f,.69f});
    r.draw(r.zhigongCarsWheels,root,WHITE,{.20f,.21f,.20f});
    r.draw(r.zhigongChargers,root,WHITE,{.90f,.92f,.90f});
    if (!southCampusInstalled()) r.draw(r.studioShell,root,WHITE,{.31f,.32f,.33f});
    if (!southCampusInstalled()) r.draw(r.studioGlass,root,FACADE_ATRIUM,{.76f,.80f,.79f});
    if (!southCampusInstalled()) r.draw(r.studioSign,root,STUDIO_SIGN,glm::vec3(1),{1,1},4);
    if (!southCampusInstalled()) r.draw(r.studioColumns,root,WHITE,{1.02f,1.02f,1.0f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiliGlass,root,FACADE_ATRIUM,{.82f,.86f,.86f});
    if (!southCampusInstalled()) r.draw(r.zhiliFrame,root,WHITE,{.98f,.98f,.96f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiliSide,root,FACADE_ZHILI_SIDE,{1.0f,1.0f,.98f},{1,1},4);
    // 致理楼 L1 的水平窗带、入口及连接 L3 的多层步行桥。
    if (!southCampusInstalled()) r.draw(r.zhiliAShell,root,WHITE,{1.03f,1.03f,1.0f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiliAGlass,root,GLASS,{.69f,.80f,.82f});
    if (!southCampusInstalled()) r.draw(r.zhiliAFrame,root,WHITE,{.48f,.52f,.52f});
    if (!southCampusInstalled()) r.draw(r.zhiliASign,root,ZHILI_A_SIGN,glm::vec3(1),{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiliHighWalkways,root,WHITE,{.90f,.91f,.88f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiliHighRails,root,WHITE,{.48f,.52f,.51f});
    // 地图和实景中的高层悬挑体有厚白框与内退玻璃，不用贴图伪装为平面。
    if (!southCampusInstalled()) r.draw(r.zhiliCrown,root,WHITE,{1.10f,1.10f,1.07f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.zhiliCrownGlass,root,FACADE_ATRIUM,{.79f,.88f,.88f});
    if (!southCampusInstalled()) r.draw(r.zhiliCrownFrame,root,WHITE,{1.05f,1.05f,1.02f},{1,1},4);
    // 汇萃楼根据总平面图区分三层基座、L 形玻璃高层与屋顶舞台体量。
    r.draw(r.huicuiShell,root,WHITE,{1.05f,1.05f,1.03f},{1,1},4);
    r.draw(r.huicuiGlass,root,FACADE_ATRIUM,{.84f,.91f,.94f});
    r.draw(r.huicuiFrames,root,WHITE,{1.06f,1.06f,1.04f},{1,1},4);
    if (r.buildings.huicuiAsset) {
        r.buildings.huicuiAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.huicuiAsset->maximumAngle(),
                           nullptr,false,{"paving"});
    } else {
        r.draw(r.huicuiUpper,root,FACADE_ATRIUM,{.74f,.83f,.90f});
        r.draw(r.huicuiStage,root,WHITE,{1.03f,1.03f,1.01f},{1,1},4);
    }
    r.draw(r.huicuiSkylights,root,FACADE_ATRIUM,{.76f,.84f,.89f});
    if (r.buildings.huiyiAsset) {
        // 北梯局部低于邻近坡面，以独立挡边封住地面接缝。
        r.draw(r.huiyiBanks,root,CONCRETE,{.73f,.72f,.67f},{1,1},WALKWAY_FINISH);
        r.buildings.huiyiAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.huiyiAsset->maximumAngle(),
                          nullptr,false,{"paving"});
    }
    if (r.buildings.wuyuzhangAsset)
        r.buildings.wuyuzhangAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.wuyuzhangAsset->maximumAngle(),
                              nullptr,false,{"stone"});
    if (r.buildings.huiyuAsset)
        r.buildings.huiyuAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.huiyuAsset->maximumAngle(),
                          nullptr,false,{"terrace","foyer"});
    if (southCampusInstalled()) {
        const GLuint program=r.depthPass ? r.depth : r.scene;
        // 九个验收模型共用原生资产渲染器，裙楼接段采用 Blender 合装复核的网格。
        for (size_t i=0;i<r.buildings.southCampusAssets.size();++i) {
            auto& asset=r.buildings.southCampusAssets[i];
            asset->draw(program,r.depthPass,root,asset->maximumAngle(),
                        i==0 ? "stair_glass" : nullptr,false,{"paving","pavers","stone","warm_deck"});
        }
        r.draw(r.southDeckJoin,root,CAMPUS_SIDEWALK,{.93f,.92f,.87f},{1,1},WALKWAY_FINISH);
        r.draw(r.southDeckFascia,root,CONCRETE,{.80f,.81f,.77f});
        r.draw(r.southDeckRail,root,WHITE,{.47f,.50f,.49f});
    } else {
        r.draw(r.wallTeng,root,FACADE_TENG,glm::vec3(1));
    }
    r.draw(r.wallZhai,root,FACADE_ZHAI,glm::vec3(1));
    r.draw(r.zhaiStone,root,CONCRETE,{.48f,.49f,.48f});
    r.draw(r.zhaiPaving,root,CAMPUS_SIDEWALK,{.90f,.91f,.89f});
    r.draw(r.landmarkGlass,root,FACADE_ATRIUM,glm::vec3(1));
    r.draw(r.roofs,root,CONCRETE,{.91f,.92f,.89f},{1,1});
    // 南区饭堂按照片表达密集白色格栅、红色楼层牌及二层外廊。
    if (!southCampusInstalled()) r.draw(r.canteenGlass,root,FACADE_ATRIUM,{1.12f,1.20f,1.22f});
    if (!southCampusInstalled()) r.draw(r.canteenFrame,root,WHITE,{1.04f,1.04f,1.02f},{1,1},4);
    if (!southCampusInstalled()) r.draw(r.canteenRoof,root,HUIZI_ROOF,{.82f,.83f,.80f});
    if (!southCampusInstalled()) r.draw(r.canteenSign,root,CANTEEN_SIGN,glm::vec3(1),{1,1},4);
    if (r.buildings.archiveAsset) {
        r.buildings.archiveAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.archiveAsset->maximumAngle(),
                            nullptr,false,{"plaza","hall"});
    } else {
        r.draw(r.archiveWall,root,CONCRETE,{.92f,.93f,.89f});
        r.draw(r.archiveSeal,root,ARCHIVE_SEAL,glm::vec3(1));
        r.draw(r.archiveFins,root,WHITE,{.76f,.79f,.76f});
        r.draw(r.archiveDoor,root,FACADE_ATRIUM,{.85f,.90f,.88f});
    }
    r.draw(r.bridge,root,CONCRETE,{.76f,.78f,.75f},{1,1});
    r.draw(r.bridgeRoad,root,WHITE,{.33f,.36f,.35f});
    r.draw(r.bridgeMarkings,root,WHITE,{.85f,.84f,.77f});
    r.draw(r.zhounanYellow,root,WHITE,{.92f,.68f,.10f});
    r.draw(r.bridgeSupport,root,CONCRETE,{.75f,.78f,.76f});
    // 周南桥主跨用双层桥板及钢管斜撑表达可见结构，标高与管径为估计。
    r.draw(r.bridgeLower,root,CONCRETE,{.76f,.78f,.76f});
    r.draw(r.zhounanZhaiTreads,root,ZHOUNAN_ZHAI_TILE,glm::vec3(1));
    r.draw(r.zhounanZhaiWalls,root,CONCRETE,{.79f,.82f,.81f});
    // 桥下为受遮挡的浅色混凝土板，适当提高环境光以保留横梁和空间层次。
    r.draw(r.zhounanCeiling,root,WHITE,{.94f,.95f,.92f},{1,1},4);
    r.draw(r.bridgeTruss,root,WHITE,{.67f,.71f,.70f});
    r.draw(r.zhounanPots,root,WHITE,{.91f,.91f,.87f});
    r.draw(r.zhounanPlants,root,WHITE,{.26f,.48f,.16f},{1,1},2);
    r.draw(r.bridgeRoof,root,CONCRETE,{.92f,.94f,.91f});
    r.draw(r.bridgeRails,root,WHITE,{.78f,.82f,.80f},{1,1});
    // 跑道与球场使用独立高分辨率纹理；球门保留立体几何。
    if (r.buildings.stadiumAsset) {
        r.buildings.stadiumAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                            nullptr,false,{"concrete","entry_treads"});
    } else {
        r.draw(r.stadiumSurface,root,STADIUM_SURFACE,glm::vec3(1));
        r.draw(r.stadiumGoals,root,WHITE,{.91f,.92f,.87f});
        r.draw(r.stadiumEntryPaving,root,STADIUM_ENTRY_PAVING,glm::vec3(1));
        r.draw(r.stadiumEntryEdges,root,CONCRETE,{.83f,.83f,.80f});
        r.draw(r.stadiumEntryMetal,root,WHITE,{.83f,.85f,.83f});
        r.draw(r.standBase,root,CONCRETE,{.83f,.84f,.81f});
        r.draw(r.redStands,root,STADIUM_SEAT,{.95f,.24f,.18f});
        r.draw(r.blueStands,root,STADIUM_SEAT,{.20f,.45f,.70f});
        r.draw(r.orangeStands,root,STADIUM_SEAT,{1.02f,.43f,.14f});
        r.draw(r.yellowStands,root,STADIUM_SEAT,{1.05f,.82f,.15f});
        r.draw(r.standLines,root,WHITE,{.83f,.84f,.80f});
        r.draw(r.stadiumCanopy,root,WHITE,{.95f,.96f,.92f});
        r.draw(r.stadiumMasts,root,WHITE,{.83f,.85f,.83f});
        r.draw(r.stadiumLamps,root,WHITE,{.97f,.94f,.86f});
    }
    // 运动广场与至柔馆的球场位于高架平台；两处高度为资料约束下的估计。
    r.draw(r.sportsShell,root,CONCRETE,{.78f,.80f,.77f});
    r.draw(r.sportsRoof,root,CONCRETE,{.84f,.85f,.82f});
    r.draw(r.basketballCourt,root,BASKETBALL_COURT,glm::vec3(1));
    if (r.buildings.zhirouAsset)
        r.buildings.zhirouAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                           nullptr,false,{"paving","warm_stone"});
    else
        r.draw(r.tennisCourt,root,TENNIS_COURT,glm::vec3(1));
    r.draw(r.sportsRails,root,WHITE,{.76f,.80f,.78f});
    // 依据照片概括篮架、围网与照明；网面保留透明孔洞，不遮挡场地。
    r.draw(r.basketballBoards,root,WHITE,{.79f,.87f,.86f});
    r.draw(r.basketballRims,root,WHITE,{.76f,.24f,.13f});
    r.draw(r.sportsNetting,root,SPORTS_FENCE,glm::vec3(1));
    // 石头坞及南秋馆依据 2026 年实景制作，平台高差与局部构造为近似。
    if (!r.buildings.stonePlazaAsset) r.draw(r.wallFortress,root,FACADE_FORTRESS,glm::vec3(1));
    // 学活两翼基础与坡地相接；中庭不使用该基础墙封闭。
    if (r.buildings.huiyunAsset) {
        r.buildings.huiyunAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,huiyunCanopyMaterial);
    } else {
        r.draw(r.activityFoundation,root,CONCRETE,{.67f,.68f,.65f});
        r.draw(r.wallActivity,root,FACADE_ACTIVITY,glm::vec3(1));
    }
    if (r.buildings.stonePlazaAsset) {
        r.buildings.stonePlazaAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                               stonePlazaCanopyMaterial,false,{"path","plaza"});
    } else {
        r.draw(r.stonePlaza,root,STONE_PLAZA,glm::vec3(1));
        r.draw(r.stoneCanopies,root,WHITE,{.95f,.96f,.91f});
    }
    if (r.buildings.nanqiuAsset) {
        r.buildings.nanqiuAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,"water",false,{"path"});
    } else {
        r.draw(r.stoneShell,root,CONCRETE,{.78f,.79f,.75f});
        r.draw(r.stoneFlat,root,CONCRETE,{.91f,.92f,.88f});
        r.draw(r.southPool,root,SOUTH_POOL,glm::vec3(1),{1,1},1);
        r.draw(r.stoneRails,root,WHITE,{.90f,.92f,.88f});
    }
    // 元平体育馆的门廊、桁架和浮雕，以及北夏馆的两个露天泳池。
    r.draw(r.yuanpingFoundation,root,CONCRETE,{.69f,.70f,.67f});
    if (r.buildings.yuanpingAsset) {
        r.buildings.yuanpingAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                              nullptr,false,{"entry_paving_texture","outdoor_steps"});
    } else {
        r.draw(r.yuanpingShell,root,WHITE,{.90f,.91f,.88f});
        r.draw(r.yuanpingBase,root,FACADE_STRIP,{.72f,.75f,.74f});
        r.draw(r.yuanpingRoof,root,WHITE,{.95f,.96f,.94f});
        r.draw(r.yuanpingTruss,root,WHITE,{.62f,.65f,.64f});
        r.draw(r.yuanpingRelief,root,YUANPING_RELIEF,glm::vec3(1));
        r.draw(r.yuanpingSeal,root,YUANPING_SEAL,glm::vec3(1));
        r.draw(r.yuanpingGlass,root,GLASS,{.55f,.65f,.68f});
        r.draw(r.yuanpingSteps,root,CONCRETE,{.87f,.88f,.84f});
        r.draw(r.yuanpingName,root,YUANPING_NAME,glm::vec3(1));
        r.draw(r.yuanpingGarden,root,WHITE,{.34f,.48f,.22f});
        r.draw(r.yuanpingEntryPaving,root,YUANPING_ENTRY_PAVING,glm::vec3(1));
    }
    if (r.buildings.beixiaAsset) {
        r.buildings.beixiaAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                           "competition_water",false,{"deck","coping"},3,CampusAsset::Geometry::all,"practice_water");
    } else {
        r.draw(r.beixiaShell,root,WHITE,{.85f,.87f,.85f});
        r.draw(r.beixiaRoof,root,WHITE,{.25f,.54f,.69f});
        r.draw(r.beixiaUnder,root,WHITE,{.35f,.42f,.43f});
        r.draw(r.beixiaFrame,root,WHITE,{.45f,.52f,.53f});
        r.draw(r.beixiaSeats,root,WHITE,{.32f,.57f,.75f});
        r.draw(r.beixiaDeck,root,CONCRETE,{.93f,.93f,.89f});
        r.draw(r.beixiaLanes,root,SOUTH_POOL,glm::vec3(1),{1,1},1);
        r.draw(r.beixiaPractice,root,WHITE,{.28f,.71f,.81f});
        r.draw(r.beixiaCoping,root,WHITE,{.93f,.94f,.89f});
    }
    // 高尔夫场弧形击球棚与距离牌按地图及照片近似。
    if (r.buildings.golfAsset) {
        // 预览中的梯顶小门留在开启位置，以展示通往上层击球廊的模型路线。
        r.buildings.golfAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.golfAsset->maximumAngle(),
                         nullptr,false,{"concrete"});
    } else {
        r.draw(r.golfFloor,root,CONCRETE,{.83f,.84f,.79f});
        r.draw(r.golfRoof,root,WHITE,{.91f,.91f,.86f});
        r.draw(r.golfFrame,root,WHITE,{.67f,.70f,.66f});
        r.draw(r.golfMats,root,WHITE,{.17f,.38f,.17f});
        r.draw(r.golfSigns,root,GOLF_DISTANCE,glm::vec3(1));
    }
    // 时光广场日晷按地图点位及校方照片概括，盘面倾角和尺寸为估计。
    r.draw(r.sundialStone,root,SUNDIAL_STONE,glm::vec3(1));
    r.draw(r.sundialFace,root,SUNDIAL_FACE,glm::vec3(1));
    r.draw(r.sundialPointer,root,WHITE,{.62f,.65f,.62f});
    r.draw(r.timeCurb,root,CONCRETE,{.94f,.94f,.90f});
    r.draw(r.timeHedges,root,WHITE,{.31f,.45f,.19f});
    r.draw(r.timeHedgeLeaves,root,TREE_CLUSTER,{.73f,.89f,.67f});
    if (r.buildings.alumniAsset)
        r.buildings.alumniAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,"entryglass",false,{"paving"});
    else
        r.draw(r.alumniGarden,root,GRASS,{.87f,.96f,.80f});

    // 三处标志建筑单独建模；位置由对应 OSM 建筑轮廓定位。
    if (r.buildings.huidianAsset) {
        r.buildings.huidianAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,r.buildings.huidianAsset->maximumAngle(),
                            nullptr,false,{"entry_mosaic","warm_paving"});
    } else {
        glm::mat4 north = turned(moved(root,-126.4f,r.heights.at(-126.4f,-102.9f),-102.9f),11,0,1,0);
        northLibrary(r,north);
        r.draw(r.northUpperDeck,root,CONCRETE,{.94f,.96f,.94f});
        r.draw(r.northUpperStairs,root,CONCRETE,{.94f,.96f,.94f});
        r.draw(r.northUpperRails,root,WHITE,{.72f,.75f,.73f});
        r.draw(r.northEntryFrames,root,WHITE,{.43f,.50f,.52f});
    }
    r.draw(r.northEntrySteps,root,CONCRETE,{.87f,.88f,.84f},{1,1},WALKWAY_FINISH);
    r.draw(r.northEntryPaving,root,NORTH_LIBRARY_ENTRY_PAVING,glm::vec3(1),{1,1},WALKWAY_FINISH);
    r.draw(r.northEntryEdges,root,STONE,{.83f,.85f,.82f},{1,1},WALKWAY_FINISH);
    r.draw(r.northForecourt,root,NORTH_LIBRARY_FORECOURT,glm::vec3(1),{1,1},WALKWAY_FINISH);
    r.draw(r.northEntryDrain,root,WHITE,{.29f,.33f,.34f});
    glm::mat4 south = turned(moved(root,-62.4f,r.heights.at(-62.4f,128.1f),128.1f),11,0,1,0);
    if (r.buildings.huizhiAsset) {
        r.buildings.huizhiAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,
                            r.buildings.huizhiAsset->maximumAngle(),huizhiGuardMaterial);
    } else {
        southLibrary(r,scaled(south,2.0f,1.42f,2.4f));
    }
    glm::mat4 science = moved(root,-12.3f,r.heights.at(-12.3f,-300.3f),-300.3f);
    if (r.buildings.huixingAsset) {
        r.buildings.huixingAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,
                             nullptr,false,{"entry_paving","entry_step_stone"});
    } else {
        huixing(r,science);
        r.draw(r.huixingSteps,root,STONE,{.87f,.88f,.82f},{1,1},WALKWAY_FINISH);
        r.draw(r.huixingEntryPaving,root,PAVING,{.83f,.82f,.79f},{1,1},WALKWAY_FINISH);
    }
    // 北广场绿篱使用航拍对齐的独立校园图层。
    r.draw(r.huixingHedges,root,WHITE,{.34f,.48f,.25f});
    r.roadFurniture.draw(r.depthPass ? r.depth : r.scene,r.depthPass,root);
    r.landscape.draw(r.depthPass ? r.depth : r.scene,r.depthPass,root);
    r.gates.draw(r.depthPass ? r.depth : r.scene,r.depthPass,root);
    r.southEvening.draw(r,root,WHITE);
    if (r.buildings.lideAsset && includeMoving)
        r.buildings.lideAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,s.lideAngle);
    if (r.buildings.litianAsset) r.buildings.litianAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.lishanAsset) r.buildings.lishanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.experimentalCanteenAsset)
        r.buildings.experimentalCanteenAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.yujuanAsset) r.buildings.yujuanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.penglaiAsset) r.buildings.penglaiAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.fenghuaiYinhuaAsset)
        r.buildings.fenghuaiYinhuaAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    for (const auto& asset:r.buildings.newZhaiAssets)
        if (asset) asset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.benyuanAsset) r.buildings.benyuanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.lingxiaoAsset) r.buildings.lingxiaoAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.milanAsset) r.buildings.milanAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.taoliAsset)
        r.buildings.taoliAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,nullptr,false,{"paving"});
    if (r.buildings.internationalAsset)
        r.buildings.internationalAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,internationalCanopyMaterial);
    if (r.buildings.huiguangAsset) r.buildings.huiguangAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    if (r.buildings.huizhenAsset) r.buildings.huizhenAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f);
    r.draw(r.internationalApronReturns,root,CONCRETE,{.72f,.71f,.67f},{1,1},WALKWAY_FINISH);
    r.draw(r.litianEntryReturns,root,CONCRETE,{.72f,.72f,.68f},{1,1},WALKWAY_FINISH);
    r.draw(r.eastDormGradeReturns,root,CONCRETE,{.68f,.68f,.64f},{1,1},WALKWAY_FINISH);
    r.qiaoyuanDorms.draw(r.depthPass ? r.depth : r.scene,r.depthPass,root);
    if (r.buildings.qiaoyuanOneAsset)
        r.buildings.qiaoyuanOneAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,nullptr,false,{"paving"});
    if (r.buildings.qiaoyuanTwoAsset)
        r.buildings.qiaoyuanTwoAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,0.0f,"canopy",false,{"paving"});
    r.southDorms.draw(r.depthPass ? r.depth : r.scene,r.depthPass,root);
    r.southSpine.draw(r.depthPass ? r.depth : r.scene,r.depthPass,root);
    zhiyuanLawnSign(r,root);
    starPlaza(r,moved(root,291,r.heights.at(291,-400),-400));

    // 两馆之间的“天地人和”雕塑及可交互的小巴保留层级变换。
    glm::mat4 plaza = armillaryPlaza(r,root);
    fountainBase(r,plaza);
    if(includeMoving)armillary(r,plaza,s);
    // 主轴留空，棕榈沿南馆前场和水景一侧分组，不栽在广场小径上。
    for (int i=0;i<6;++i) royalPalm(r,root,plazaPalms[i].x,plazaPalms[i].y,9.2f+i*.51f,15+i);
    if (includeMoving) bus(r,root,s);
    r.trees();
    // 北门入校路两侧有棕榈列植的文字记载；数量和逐棵点位按道路近似。
    const float legongPalmZ[]={-668,-648,-628,-608,-588,-568,-548,-488,-468};
    for (int i=0;i<9;++i) for (int side=-1;side<=1;side+=2) {
        float z=legongPalmZ[i], x=286.0f+(z+688.0f)*.019f+side*12.5f;
        royalPalm(r,root,x,z,9.4f+(i%3)*.65f,i*2+(side>0));
    }
    const float palmX[]={-107,-102,-97,-92,-63,-57,-51,-45,-39,-33};
    for (int i=0;i<10;++i) {
        float z=109.0f-.194f*(palmX[i]+65.0f);
        royalPalm(r,root,palmX[i],z,9.0f+(i%4)*.7f,i);
    }
    // 北馆入口两侧的棕榈群参照航拍和入口照片，具体株数、点位未实测。
    const glm::vec2 northPalm[]={{-142,-62},{-146,-56},{-97,-71},{-92,-66}};
    for (int i=0;i<4;++i) royalPalm(r,root,northPalm[i].x,northPalm[i].y,9.5f+(i%2)*1.2f,i+10);
    // 教学楼旧照中平台一端可见棕榈，位置及株数按照片概括。
    const glm::vec2 teachingPalm[]={{-25,45},{-27,47},{-23,48}};
    for (int i=0;i<3;++i) {
        glm::mat4 base=moved(root,0,r.heights.at(teachingPalm[i].x,teachingPalm[i].y),0);
        palm(r,base,teachingPalm[i].x,teachingPalm[i].y,6.2f+i*.35f,i+20);
    }
    // 场馆门廊两侧照片可见种植池与热带植物；株数及位置按照片近似。
    const glm::vec2 gymPalms[]={{250.8f,-368.6f},{249.7f,-372.5f},{240.6f,-403.2f},{239.5f,-407.0f}};
    glm::mat4 gymPlantBase=moved(root,0,r.heights.at(204.1f,-373.8f)-.1f,0);
    for (int i=0;i<4;++i) palm(r,gymPlantBase,gymPalms[i].x,gymPalms[i].y,4.3f+(i%2)*.4f,i+30);
    // 汇元楼校名旁的低矮树冠以简单几何近似，具体树形和位置未经测量。
    glm::mat4 officePlant=moved(root,-224.3f,r.heights.at(-224.3f,-16.0f)+.68f,-16.0f);
    cylinder(r,officePlant,{0,.7f,0},{.25f,1.4f,.25f},STONE,{.48f,.40f,.29f});
    const glm::vec3 officeCrown[]={{-1.0f,1.65f,0},{.2f,1.95f,.2f},{1.0f,1.5f,-.2f}};
    for (int i=0;i<3;++i)
        r.draw(r.sphere,scaled(moved(officePlant,officeCrown[i].x,officeCrown[i].y,officeCrown[i].z),
                               1.7f,.55f,1.15f),WHITE,{.25f,.42f,.20f},glm::vec2(1),2);
    // 上文山湖西岸实景中的树木与小型热带植物；具体株型和尺度按照片近似。
    const float lakeY=r.heights.at(-377,190);
    tree(r,moved(root,0,lakeY+1.07f,0),-381.5f,185.5f,2.22f,5);
    // 弧形花池上按照片分组布置高棕榈。直接使用台面高度，防止树干陷进水下地形。
    for (int i=0;i<6;++i) {
        float a=std::atan2(.69f,.72f)+glm::radians(-57.f+i*22.8f);
        float x=-377+8.4f*std::cos(a),z=190+8.4f*std::sin(a);
        royalPalm(r,moved(root,0,lakeY+1.24f-r.heights.at(x,z),0),x,z,9.75f+(i*3%7)*.69f,i+40);
    }
    fountainWater(r,plaza,s);
    if (!r.depthPass) {
        // 召南桥玻璃护栏不写入深度，也不投射不透明阴影。
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
        r.gates.draw(r.scene,false,root,true);
        // 只在透明阶段绘制留学生楼的棚板，钢桁架仍走不透明和阴影路径。
        if (r.buildings.internationalAsset)
            r.buildings.internationalAsset->draw(r.scene,false,root,0.0f,internationalCanopyMaterial,true);
        if (r.buildings.huiyunAsset)
            r.buildings.huiyunAsset->draw(r.scene,false,root,0.0f,huiyunCanopyMaterial,true);
        if (r.buildings.stonePlazaAsset)
            r.buildings.stonePlazaAsset->draw(r.scene,false,root,0.0f,stonePlazaCanopyMaterial,true);
        if (r.buildings.nanqiuAsset && !r.reflectionPass)
            r.buildings.nanqiuAsset->draw(r.scene,false,root,0.0f,"water",true,{},POOL_FINISH);
        if (r.buildings.beixiaAsset && !r.reflectionPass)
            r.buildings.beixiaAsset->draw(r.scene,false,root,0.0f,"competition_water",true,{},POOL_FINISH,
                               CampusAsset::Geometry::all,"practice_water");
        if (r.buildings.kaifengAsset)
            r.buildings.kaifengAsset->draw(r.scene,false,root,s.kaifengDoor*r.buildings.kaifengAsset->maximumAngle(),"entry_glass",true);
        if (r.buildings.qiaoyuanTwoAsset)
            r.buildings.qiaoyuanTwoAsset->draw(r.scene,false,root,0.0f,"canopy",true);
        if (r.buildings.xiyuanAsset)
            r.buildings.xiyuanAsset->draw(r.scene,false,root,0.0f,"shop_glass",true);
        if (r.buildings.alumniAsset)
            r.buildings.alumniAsset->draw(r.scene,false,root,0.0f,"entryglass",true);
        r.draw(r.bridgeGlass,root,WHITE,{.66f,.85f,.83f},{1,1},3);
        if (!r.buildings.southCampusAssets.empty()) {
            auto& canteen=r.buildings.southCampusAssets.front();
            canteen->draw(r.scene,false,root,canteen->maximumAngle(),"stair_glass",true);
        }
        // 资产的玻璃栏板单独提交，旧版栏板只在传统楼体启用。
        if (r.buildings.huizhiAsset) {
            r.buildings.huizhiAsset->draw(r.scene,false,root,r.buildings.huizhiAsset->maximumAngle(),huizhiGuardMaterial,true);
        } else {
            glm::mat4 southBuilding=turned(scaled(south,2.0f,1.42f,2.4f),180,0,1,0);
            for (float level : {8.0f,13.55f}) for (int side=-1;side<=1;side+=2)
                r.draw(r.cube,scaled(moved(southBuilding,7.05f,level+.52f,side*3.48f),5.15f,.92f,.055f),
                       GLASS,{.78f,.94f,.90f},{1,1},3);
        }
        // 汇星楼屋顶交通筒的玻璃包围可透见内部实体和已绘制的细金属框架。
        if (!r.buildings.huixingAsset)
            r.draw(r.cube,scaled(moved(science,-.51f,83.75f,1.53f),12.44f,22.5f,24.17f),
                   GLASS,{.73f,.91f,.89f},{1,1},3);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
    }
}
