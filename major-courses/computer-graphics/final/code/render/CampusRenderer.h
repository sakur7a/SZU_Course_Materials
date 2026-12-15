#pragma once
// OpenGL 场景资源、纹理、缓冲与绘制接口。
class Renderer {
public:
    tianren::Fountain fountain;
    CampusContact contact;
    CampusProbe bronzeProbe;
    wenshan::Vista lakeVista;
    CampusLampShadows localShadows;
    streets::Layer streetLayer;
    zhili::District southEvening;
    zhili::Students students;
    bool widePass=false;
    bool lampDepthPass=false;
    Mesh siteLightPole{campusLight::lampGeometry(false)},siteLightHead{campusLight::lampGeometry(true)};
    Mesh cube, cylinder, sphere, torus, heart, signPlane, huixingFrame, northLibraryWindows, treeBark, treeLeaves, nearLeafCards, palmMesh, royalPalmLeaves, farTrunk, farCrown, farLeafCards;
    TerrainHeights heights;
    Mesh terrain, northCityGround;
    LakeSurface campusWater;
    LakeSurface fountainMirror{tianren::fan()};
    Mesh waterBank, wenshanTerraces, wenshanPaving, wenshanAncientStone, wenshanAncientStonePlanting, wallCream, wallRed, wallCity, wallHuiyan, wallStrip, wallPerforated, wallTeng, landmarkGlass, roofs;
    Mesh canteenGlass, canteenFrame, canteenRoof, canteenSign;
    Mesh roadSurface, roadCurbs, dujuanTrail, dujuanBoardwalk;
    Mesh networkSidewalk, networkPaths, networkShrubs, networkStairs, lideWalk, lideWalkEdge, annotatedShrubs;
    Mesh corridorPaving, corridorLawn;
    LawnBlades corridorBlades;
    Mesh corridorBed, corridorCurbs, corridorLeaves;
    Mesh networkVerges, networkVergeGrass, networkLamps, networkLampHeads;
    Mesh shuttleBody, shuttleMetal, shuttleInterior, shuttleSeats, shuttleGlass, shuttleLamps, shuttleSign;
    Mesh swanAdult, swanFeather, swanBill, swanBillTip, swanAdultEye, swanChick, swanChickWing, swanChickBill, swanChickEye, swanWake;
    Mesh kaifengShell, kaifengRoof, kaifengWindows, kaifengYellow, kaifengRed, kaifengFrame, kaifengRail;
    Mesh kaifengStairs, kaifengApron, kaifengInterior, kaifengFurniture, kaifengDoorGlass, kaifengDoorFrame;
    Mesh gardenWalk, gardenBrick, gardenMulch, gardenFrame, gardenWords, gardenWood, gardenWoodTops, gardenPlants, gardenPlantsLight, gardenStones;
    Mesh xiyuanWall, xiyuanFrame, xiyuanRailing, shopGlass, shopFrames, shopSigns, shopCanopy, shopShell, shopRoof, shopPaving, shopBicycle;
    Mesh shopOppositePaving, shopMembrane, shopAwningFrame, shopBaseDark, shopBaseBrick, shopRedPaving, shopPlantBed, shopPlantLeaves, shopMannerWall;
    Mesh archiveWall, archiveSeal, archiveFins, archiveDoor;
    Mesh bridge, bridgeRails, bridgeRoof, bridgeSupport, bridgeRoad, bridgeMarkings, bridgeLower, bridgeTruss, bridgeGlass;
    Mesh zhounanYellow, zhounanPots, zhounanPlants, zhounanCeiling;
    Mesh zhounanZhaiTreads, zhounanZhaiWalls;
    Mesh redStands, blueStands, orangeStands, yellowStands, standBase, standLines, stadiumCanopy, stadiumMasts, stadiumLamps;
    Mesh stadiumSurface, stadiumGoals, stadiumEntryPaving, stadiumEntryEdges, stadiumEntryMetal;
    Mesh northEntrySteps,northEntryPaving,northEntryEdges,northUpperDeck,northUpperStairs,northUpperRails,northEntryFrames;
    Mesh northForecourt,northEntryDrain;
    Mesh sportsShell, sportsRoof, basketballCourt, tennisCourt, sportsRails, sportsNetting, basketballBoards, basketballRims;
    Mesh wallFortress, wallActivity, activityFoundation, teachersFoundation, northsportsFoundation, southdormFoundation, windzhaiFoundation, huiwenroadFoundation, facultyroadFoundation, wallHuiwen, huiwenDetail, huiwenTerrace, huiwenRed, huiwenSteps;
    Mesh zhiyiShell, zhiyiGlass, zhiyiVents, zhiyiRails, zhiyiPodium, zhiyiSkywalk, zhiyiSkyRails;
    Mesh zhizhenShell, zhizhenGlass, zhizhenSide, zhizhenFrame, zhizhenPodium;
    Mesh zhizhiShell, zhizhiGlass, zhizhiFrame, l4Glass, l4Frame, l4Garden, l4Equipment;
    Mesh zhigongShell, zhigongGlass, zhigongDark, zhigongPerforated, zhigongLouvers, zhigongRails, zhigongSteps, zhigongSign;
    Mesh zhigongCarsLight, zhigongCarsDark, zhigongCarsGlass, zhigongCarsWheels, zhigongChargers;
    Mesh studioShell, studioGlass, studioSign, studioColumns;
    Mesh zhiliGlass, zhiliFrame, zhiliSide;
    Mesh zhiliAShell, zhiliAGlass, zhiliAFrame, zhiliASign, zhiliHighWalkways, zhiliHighRails;
    Mesh zhiliCrown, zhiliCrownGlass, zhiliCrownFrame;
    Mesh huicuiShell, huicuiGlass, huicuiUpper, huicuiStage, huicuiFrames, huicuiSkylights, huiyiBanks;
    Mesh southDeckJoin,southDeckFascia,southDeckRail;
    Mesh crossingAprons,crossingWarning,crossingDomes,zhichengRoad,zhichengMarkings,zhichengSidewalk,zhichengVerge;
    Mesh huiziShell, huiziGround, huiziCanopy, huiziPaving, huiziRoof, huiziEquipment;
    Mesh huiyuanShell, huiyuanGround, huiyuanSign, huiyuanMotto, huiyuanPaving, huiyuanPlanting, huiyuanEntryRoof;
    Mesh yanhuiRoof, yanhuiUnder, yanhuiSteel, yanhuiStone, yanhuiFloor, yanhuiSeats, yanhuiSeatDetail, yanhuiStage, yanhuiScreen, yanhuiSteps, yanhuiSeams, yanhuiPineTrunks, yanhuiPineCrowns;
    Mesh huixingSteps, huixingEntryPaving, huixingHedges;
    Mesh stoneShell, stoneFlat, stonePlaza, southPool, stoneCanopies, stoneRails;
    Mesh yuanpingShell, yuanpingBase, yuanpingFoundation, yuanpingRoof, yuanpingTruss, yuanpingRelief, yuanpingSeal, yuanpingGlass, yuanpingSteps, yuanpingName, yuanpingGarden, yuanpingEntryPaving;
    Mesh beixiaShell, beixiaRoof, beixiaFrame, beixiaSeats, beixiaDeck, beixiaLanes, beixiaPractice, beixiaCoping, beixiaUnder;
    Mesh golfFloor, golfRoof, golfFrame, golfMats, golfSigns;
    Mesh sundialFace, sundialStone, sundialPointer, timePaving, timeCurb, timeHedges, timeHedgeLeaves;
    Mesh wallZhai, zhaiStone, zhaiPaving, alumniGarden;
    ShuttleRoute shuttleRoute;
    SwanRoute swanRoute;
    KaifengEntry kaifengEntry;
    WalkSurfaces walking;
    std::unique_ptr<CampusAvatar> avatar;
    const Mesh* avatarPose=nullptr;
    BuildingTextures buildingTextures;
    CampusBuildings buildings;
    Mesh internationalApronReturns;
    Mesh litianEntryReturns,eastDormGradeReturns;
    CampusModelLayers roadPaint,roadFurniture,landscape,gates,qiaoyuanDorms,southDorms,southSpine;
    PlaceLabels placeLabels;
    GLuint scene, depth, sky, shadowFbo, shadowTexture, groundDetail, shoreDistance, curbDistance, emptyVao, nearInstanceVbo, farInstanceVbo;
    CampusMaterials textures;
    GLuint staticShadowFbo=0,staticShadowTexture=0,understory=0;
    GLuint finishArray=0,lampTable=0,wideFbo=0,wideTexture=0;
    int wideLighting=-1,wideTimeKey=-1;
    glm::mat4 wideSpace{1.f};
    GLsizei nearTreeCount, farTreeCount;
    const std::vector<glm::vec4>& treePositions=campusTreePositions();
    bool depthPass, reflectionPass;
    glm::mat4 lightSpace, shadowView{1.0f}, treeView{1.0f};
    glm::vec3 treeEye{0.0f};
    bool staticShadowReady=false, treesPrepared=false;
    unsigned staticShadowReuses=0;
    struct MeshUniforms {
        GLint instancing,model,cutout,color,scale,surface;
    };
    MeshUniforms sceneMeshUniforms,depthMeshUniforms;

    static MeshUniforms meshUniforms(GLuint program) {
        return {glGetUniformLocation(program,"useInstancing"),glGetUniformLocation(program,"model"),
                glGetUniformLocation(program,"alphaCutout"),glGetUniformLocation(program,"baseColor"),
                glGetUniformLocation(program,"textureScale"),glGetUniformLocation(program,"surfaceType")};
    }

    Renderer(CampusBuildings&& prepared,GroundJobs& site) : streetLayer(*site.streets),
                 cube(cubeGeometry()), cylinder(cylinderGeometry()), sphere(sphereGeometry()),
                 torus(torusGeometry()), heart(heartGeometry()), signPlane(signPlaneGeometry()), huixingFrame(huixingFrameGeometry()), northLibraryWindows(northLibraryWindowGeometry()), treeBark(grove::wood(true)),
                 treeLeaves(grove::foliage(true,false)), nearLeafCards(grove::foliage(true,true)), palmMesh(readMesh("assets/palm.mesh")), royalPalmLeaves(grove::palmLeaves()),
                 farTrunk(grove::wood(false)), farCrown(grove::foliage(false,false)), farLeafCards(grove::foliage(false,true)),
                 heights(std::move(*site.heights)), terrain(*site.terrain),
                 northCityGround(readMesh("assets/campus-north-city-ground.mesh")), campusWater(readMesh("assets/campus-water.mesh")),
                 waterBank(readMesh("assets/campus-water-bank.mesh")), wenshanTerraces(readMesh("assets/campus-wenshan-terraces.mesh")),
                 wenshanPaving(readMesh("assets/campus-wenshan-paving-detail.mesh")), wenshanAncientStone(readMesh("assets/campus-wenshan-ancient-stone.mesh")),
                 wenshanAncientStonePlanting(readMesh("assets/campus-wenshan-ancient-stone-planting.mesh")),
                 wallCream(streets::originalWalls("cream",huideMesh("campus-wall-cream.mesh",zhirouMesh("campus-wall-cream.mesh",huizhenMesh(std::string(benyuanInstalled() ? benyuanRuntime : eastCanteenSceneRoot())+"campus-wall-cream.mesh",
                                                "campus-wall-cream.mesh"))))),
                 wallRed(streets::originalWalls("red",taoliMesh("campus-wall-red.mesh",internationalMesh(
                     eastDormsInstalled() ? eastDormRuntime : "assets/","campus-wall-red.mesh")))),
                 wallCity(readMesh(huiyanMesh("campus-wall-city.mesh","assets/campus-wall-city.mesh"))),
                 wallHuiyan(readMesh("assets/campus-wall-huiyan.mesh")),
                 wallStrip(readMesh(southCampusMesh("campus-wall-strip.mesh",huiyiMesh("campus-wall-strip.mesh",huiyunMesh("campus-wall-strip.mesh",huiziMesh("campus-wall-strip.mesh",huiyuanMesh("campus-wall-strip.mesh"))))),southCampusInstalled())),
                 wallPerforated(readMesh(southCampusMesh("campus-wall-perforated.mesh","assets/campus-wall-perforated.mesh"),southCampusInstalled())),
                 wallTeng(readMesh("assets/campus-wall-teng.mesh")),
                 landmarkGlass(readMesh(southCampusMesh("campus-landmark-glass.mesh",alumniMesh("campus-landmark-glass.mesh",nanqiuMesh("campus-landmark-glass.mesh",
                     std::string(newZhaiInstalled() ? newZhaiRuntime : "assets/")+"campus-landmark-glass.mesh"))))),
                 roofs(readMesh(southCampusMesh("campus-roofs.mesh",wuyuzhangMesh("campus-roofs.mesh",huiyiMesh("campus-roofs.mesh",huicuiMesh("campus-roofs.mesh",huiyuMesh("campus-roofs.mesh",huideMesh("campus-roofs.mesh",huiwenMesh("campus-roofs.mesh",archiveRoofs(huiyanMesh("campus-roofs.mesh",zhirouMesh("campus-roofs.mesh",alumniMesh("campus-roofs.mesh",xiyuanMesh("campus-roofs.mesh",taoliMesh("campus-roofs.mesh",nanqiuMesh("campus-roofs.mesh",huiyunMesh("campus-roofs.mesh",huiyuanMesh("campus-roofs.mesh",huizhenMesh(internationalMesh(
                     benyuanInstalled() ? benyuanRuntime : (newZhaiInstalled() ? newZhaiRuntime : eastDormSceneRoot()),
                     "campus-roofs.mesh"),"campus-roofs.mesh"))))))))))))))))))),
                 canteenGlass(readMesh("assets/campus-canteen-glass.mesh")), canteenFrame(readMesh("assets/campus-canteen-frame.mesh")),
                 canteenRoof(readMesh("assets/campus-canteen-roof.mesh")), canteenSign(readMesh("assets/campus-canteen-sign.mesh")),
                 roadSurface(*site.road),roadCurbs(*site.curbs),
                 dujuanTrail(readMesh("assets/campus-dujuan-trail.mesh")),
                 dujuanBoardwalk(readMesh("assets/campus-dujuan-boardwalk.mesh")),
                 networkSidewalk(currentSidewalk()),networkPaths(currentFootpaths()),
                 networkShrubs(site.shrubs),
                 networkStairs(readMesh("assets/campus-network-stairs.mesh")),
                 lideWalk(readMesh("assets/campus-lide-walk.mesh")), lideWalkEdge(readMesh("assets/campus-lide-walk-edge.mesh")),
                 annotatedShrubs(readMesh("assets/campus-annotated-shrubs.mesh",true)),
                 corridorPaving(readMesh("assets/campus-lide-corridor-paving.mesh")),
                 corridorLawn(readMesh("assets/campus-lide-corridor-lawn.mesh")),
                 corridorBlades(site.blades),
                 corridorBed(readMesh("assets/campus-lide-corridor-bed.mesh")),
                 corridorCurbs(readMesh("assets/campus-lide-corridor-curbs.mesh")),
                 corridorLeaves(readMesh("assets/campus-lide-corridor-leaves.mesh")),
                 networkVerges(*site.verges),networkVergeGrass(*site.grass),
                 networkLamps(fitRoadFixtures(huicuiMesh("campus-network-lamps.mesh","assets/campus-network-lamps.mesh"),24)),
                 networkLampHeads(fitRoadFixtures(huicuiMesh("campus-network-lamp-heads.mesh","assets/campus-network-lamp-heads.mesh"),48)),
                 shuttleBody(readMesh("assets/campus-shuttle-body.mesh")), shuttleMetal(readMesh("assets/campus-shuttle-metal.mesh")),
                 shuttleInterior(readMesh("assets/campus-shuttle-interior.mesh")), shuttleSeats(readMesh("assets/campus-shuttle-seats.mesh")),
                 shuttleGlass(readMesh("assets/campus-shuttle-glass.mesh")), shuttleLamps(readMesh("assets/campus-shuttle-lamps.mesh")),
                 shuttleSign(readMesh("assets/campus-shuttle-sign.mesh")),
                 swanAdult(readMesh("assets/campus-wenshan-swan-adult.mesh")), swanFeather(readMesh("assets/campus-wenshan-swan-feather.mesh")),
                 swanBill(readMesh("assets/campus-wenshan-swan-bill.mesh")), swanBillTip(readMesh("assets/campus-wenshan-swan-bill-tip.mesh")),
                 swanAdultEye(readMesh("assets/campus-wenshan-swan-adult-eye.mesh")),
                 swanChick(readMesh("assets/campus-wenshan-swan-chick.mesh")), swanChickWing(readMesh("assets/campus-wenshan-swan-chick-wing.mesh")),
                 swanChickBill(readMesh("assets/campus-wenshan-swan-chick-bill.mesh")), swanChickEye(readMesh("assets/campus-wenshan-swan-chick-eye.mesh")),
                 swanWake(readMesh("assets/campus-wenshan-swan-wake.mesh")),
                 kaifengShell(readMesh("assets/campus-kaifeng-shell.mesh")), kaifengRoof(readMesh("assets/campus-kaifeng-roof.mesh")),
                 kaifengWindows(readMesh("assets/campus-kaifeng-windows.mesh")), kaifengYellow(readMesh("assets/campus-kaifeng-yellow.mesh")),
                 kaifengRed(readMesh("assets/campus-kaifeng-red.mesh")), kaifengFrame(readMesh("assets/campus-kaifeng-frame.mesh")),
                 kaifengRail(readMesh("assets/campus-kaifeng-rail.mesh")), kaifengStairs(readMesh("assets/campus-kaifeng-stairs.mesh")),
                 kaifengApron(readMesh("assets/campus-kaifeng-apron.mesh")), kaifengInterior(readMesh("assets/campus-kaifeng-interior.mesh")),
                 kaifengFurniture(readMesh("assets/campus-kaifeng-furniture.mesh")), kaifengDoorGlass(readMesh("assets/campus-kaifeng-door-glass.mesh")),
                 kaifengDoorFrame(readMesh("assets/campus-kaifeng-door-frame.mesh")),
                 gardenWalk(readMesh(std::string(qiaoyuanTwoInstalled() ? qiaoyuanTwoRuntime : "assets/")+"campus-qiaoyuan-garden-walk.mesh")),
                 gardenBrick(readMesh("assets/campus-qiaoyuan-garden-brick.mesh")),
                 gardenMulch(readMesh("assets/campus-qiaoyuan-garden-mulch.mesh")), gardenFrame(readMesh("assets/campus-qiaoyuan-garden-frame.mesh")),
                 gardenWords(readMesh("assets/campus-qiaoyuan-garden-words.mesh")), gardenWood(readMesh("assets/campus-qiaoyuan-garden-wood.mesh")),
                 gardenWoodTops(readMesh("assets/campus-qiaoyuan-garden-wood-tops.mesh")), gardenPlants(readMesh("assets/campus-qiaoyuan-garden-plants.mesh")),
                 gardenPlantsLight(readMesh("assets/campus-qiaoyuan-garden-plants-light.mesh")), gardenStones(readMesh("assets/campus-qiaoyuan-garden-stones.mesh")),
                 xiyuanWall(readMesh("assets/campus-wall-xiyuan.mesh")), xiyuanFrame(readMesh("assets/campus-xiyuan-frame.mesh")), xiyuanRailing(readMesh("assets/campus-xiyuan-railing.mesh")),
                 shopGlass(readMesh(xiyuanMesh("campus-xiyuan-shops-glass.mesh","assets/campus-xiyuan-shops-glass.mesh"))),
                 shopFrames(readMesh(xiyuanMesh("campus-xiyuan-shops-frames.mesh","assets/campus-xiyuan-shops-frames.mesh"))),
                 shopSigns(readMesh(xiyuanMesh("campus-xiyuan-shops-signs.mesh","assets/campus-xiyuan-shops-signs.mesh"))),
                 shopCanopy(readMesh("assets/campus-xiyuan-shops-canopy.mesh")),
                 shopShell(readMesh(xiyuanMesh("campus-xiyuan-shops-shell.mesh","assets/campus-xiyuan-shops-shell.mesh"))),
                 shopRoof(readMesh("assets/campus-xiyuan-shops-roof.mesh")),
                 shopPaving(readMesh(xiyuanMesh("campus-xiyuan-shops-paving.mesh","assets/campus-xiyuan-shops-paving.mesh"))),
                 shopBicycle(readMesh("assets/campus-xiyuan-shops-bicycle.mesh")),
                 shopOppositePaving(readMesh("assets/campus-xiyuan-shops-opposite-paving.mesh")),
                 shopMembrane(readMesh("assets/campus-xiyuan-shops-membrane.mesh")), shopAwningFrame(readMesh("assets/campus-xiyuan-shops-awning-frame.mesh")),
                 shopBaseDark(readMesh(xiyuanMesh("campus-xiyuan-shops-base-dark.mesh","assets/campus-xiyuan-shops-base-dark.mesh"))),
                 shopBaseBrick(readMesh("assets/campus-xiyuan-shops-base-brick.mesh")),
                 shopRedPaving(readMesh("assets/campus-xiyuan-shops-red-paving.mesh")), shopPlantBed(readMesh("assets/campus-xiyuan-shops-plant-bed.mesh")),
                 shopPlantLeaves(readMesh("assets/campus-xiyuan-shops-plant-leaves.mesh")), shopMannerWall(readMesh("assets/campus-xiyuan-shops-manner-wall.mesh")),
                 archiveWall(readMesh("assets/campus-archive-wall.mesh")), archiveSeal(readMesh("assets/campus-archive-seal.mesh")),
                 archiveFins(readMesh("assets/campus-archive-fins.mesh")), archiveDoor(readMesh("assets/campus-archive-door.mesh")),
                 bridge(zhili::bridgeAtLanding(false)),
                 bridgeRails(zhili::bridgeAtLanding(true)),
                 bridgeRoof(readMesh(southCampusMesh("campus-bridge-roof.mesh",huiziMesh("campus-bridge-roof.mesh",huiyuanMesh("campus-bridge-roof.mesh"))))),
                 bridgeSupport(readMesh(southCampusMesh("campus-bridge-support.mesh",huiziMesh("campus-bridge-support.mesh",huiyuanMesh("campus-bridge-support.mesh"))))),
                 bridgeRoad(readMesh("assets/campus-bridge-road.mesh")), bridgeMarkings(readMesh("assets/campus-bridge-markings.mesh")),
                 bridgeLower(readMesh("assets/campus-zhounan-lower.mesh")),
                 bridgeTruss(readMesh("assets/campus-zhounan-truss.mesh")),
                 bridgeGlass(readMesh("assets/campus-zhaonan-glass.mesh")),
                 zhounanYellow(readMesh("assets/campus-zhounan-yellow.mesh")),
                 zhounanPots(readMesh("assets/campus-zhounan-pots.mesh")),
                 zhounanPlants(readMesh("assets/campus-zhounan-plants.mesh")),
                 zhounanCeiling(readMesh("assets/campus-zhounan-ceiling.mesh")),
                 zhounanZhaiTreads(readMesh("assets/campus-zhounan-zhai-treads.mesh")),
                 zhounanZhaiWalls(readMesh("assets/campus-zhounan-zhai-walls.mesh")),
                 redStands(readMesh("assets/campus-stands-red.mesh")), blueStands(readMesh("assets/campus-stands-blue.mesh")),
                 orangeStands(readMesh("assets/campus-stands-orange.mesh")), yellowStands(readMesh("assets/campus-stands-yellow.mesh")),
                 standBase(readMesh("assets/campus-stands-base.mesh")), standLines(readMesh("assets/campus-stands-lines.mesh")),
                 stadiumCanopy(readMesh("assets/campus-stadium-canopy.mesh")), stadiumMasts(readMesh("assets/campus-stadium-masts.mesh")),
                 stadiumLamps(readMesh("assets/campus-stadium-lamps.mesh")), stadiumSurface(readMesh("assets/campus-stadium-surface.mesh")),
                 stadiumGoals(readMesh("assets/campus-stadium-goals.mesh")),
                 stadiumEntryPaving(readMesh("assets/campus-stadium-entry-paving.mesh")),
                 stadiumEntryEdges(readMesh("assets/campus-stadium-entry-edges.mesh")),
                 stadiumEntryMetal(readMesh("assets/campus-stadium-entry-metal.mesh")),
                 northEntrySteps(readMesh("assets/campus-north-library-entry-steps.mesh")),
                 northEntryPaving(readMesh("assets/campus-north-library-entry-paving.mesh")),
                 northEntryEdges(readMesh("assets/campus-north-library-entry-edges.mesh")),
                 northUpperDeck(readMesh("assets/campus-north-library-upper-deck.mesh")),
                 northUpperStairs(readMesh("assets/campus-north-library-upper-stairs.mesh")),
                 northUpperRails(readMesh("assets/campus-north-library-upper-rails.mesh")),
                 northEntryFrames(readMesh("assets/campus-north-library-upper-frames.mesh")),
                 northForecourt(readMesh("assets/campus-north-library-forecourt.mesh")),
                 northEntryDrain(readMesh("assets/campus-north-library-entry-drain.mesh")),
                 sportsShell(readMesh("assets/campus-sports-shell.mesh")), sportsRoof(readMesh("assets/campus-sports-roof.mesh")),
                 basketballCourt(readMesh("assets/campus-basketball.mesh")), tennisCourt(readMesh("assets/campus-tennis.mesh")),
                 sportsRails(readMesh(zhirouMesh("campus-sports-rails.mesh","assets/campus-sports-rails.mesh"))),
                 sportsNetting(readMesh(zhirouMesh("campus-sports-netting.mesh","assets/campus-sports-netting.mesh"))),
                 basketballBoards(readMesh("assets/campus-basketball-boards.mesh")),
                 basketballRims(readMesh("assets/campus-basketball-rims.mesh")),
                 wallFortress(readMesh("assets/campus-wall-fortress.mesh")),
                 wallActivity(readMesh("assets/campus-wall-activity.mesh")),
                 activityFoundation(readMesh("assets/campus-activity-foundation.mesh")),
                 teachersFoundation(readMesh(huideMesh("campus-teachers-foundation.mesh","assets/campus-teachers-foundation.mesh"))),
                 northsportsFoundation(readMesh("assets/campus-northsports-foundation.mesh")),
                 southdormFoundation(readMesh("assets/campus-southdorm-foundation.mesh")),
                 windzhaiFoundation(eastDormsInstalled() ? std::vector<Vertex>() : readMesh("assets/campus-windzhai-foundation.mesh")),
                 huiwenroadFoundation(readMesh("assets/campus-huiwenroad-foundation.mesh")),
                 facultyroadFoundation(readMesh("assets/campus-facultyroad-foundation.mesh")),
                 wallHuiwen(readMesh("assets/campus-wall-huiwen.mesh")),
                 huiwenDetail(readMesh("assets/campus-huiwen-detail.mesh")),
                 huiwenTerrace(readMesh("assets/campus-huiwen-terrace.mesh")),
                 huiwenRed(readMesh("assets/campus-huiwen-red.mesh")),
                 huiwenSteps(readMesh("assets/campus-huiwen-steps.mesh")),
                 zhiyiShell(readMesh("assets/campus-zhiyi-shell.mesh")), zhiyiGlass(readMesh("assets/campus-zhiyi-glass.mesh")),
                 zhiyiVents(readMesh("assets/campus-zhiyi-vents.mesh")), zhiyiRails(readMesh("assets/campus-zhiyi-rails.mesh")),
                 zhiyiPodium(readMesh("assets/campus-zhiyi-podium.mesh")),
                 zhiyiSkywalk(readMesh("assets/campus-zhiyi-skywalk.mesh")), zhiyiSkyRails(readMesh("assets/campus-zhiyi-skywalk-rails.mesh")),
                 zhizhenShell(readMesh("assets/campus-zhizhen-shell.mesh")), zhizhenGlass(readMesh("assets/campus-zhizhen-glass.mesh")),
                 zhizhenSide(readMesh("assets/campus-zhizhen-side.mesh")), zhizhenFrame(readMesh("assets/campus-zhizhen-frame.mesh")),
                 zhizhenPodium(readMesh("assets/campus-zhizhen-podium.mesh")),
                 zhizhiShell(readMesh("assets/campus-zhizhi-shell.mesh")),
                 zhizhiGlass(readMesh("assets/campus-zhizhi-glass.mesh")),
                 zhizhiFrame(readMesh("assets/campus-zhizhi-frame.mesh")),
                 l4Glass(readMesh("assets/campus-l4-glass.mesh")), l4Frame(readMesh("assets/campus-l4-frame.mesh")),
                 l4Garden(readMesh("assets/campus-l4-garden.mesh")), l4Equipment(readMesh("assets/campus-l4-equipment.mesh")),
                 zhigongShell(readMesh("assets/campus-zhigong-shell.mesh")), zhigongGlass(readMesh("assets/campus-zhigong-glass.mesh")),
                 zhigongDark(readMesh("assets/campus-zhigong-dark.mesh")), zhigongPerforated(readMesh("assets/campus-zhigong-perforated.mesh")),
                 zhigongLouvers(readMesh("assets/campus-zhigong-louvers.mesh")), zhigongRails(readMesh("assets/campus-zhigong-rails.mesh")),
                 zhigongSteps(readMesh("assets/campus-zhigong-steps.mesh")), zhigongSign(readMesh("assets/campus-zhigong-sign.mesh")),
                 zhigongCarsLight(readMesh("assets/campus-zhigong-cars-light.mesh")), zhigongCarsDark(readMesh("assets/campus-zhigong-cars-dark.mesh")),
                 zhigongCarsGlass(readMesh("assets/campus-zhigong-cars-glass.mesh")), zhigongCarsWheels(readMesh("assets/campus-zhigong-cars-wheels.mesh")),
                 zhigongChargers(readMesh("assets/campus-zhigong-chargers.mesh")),
                 studioShell(readMesh("assets/campus-studio-shell.mesh")), studioGlass(readMesh("assets/campus-studio-glass.mesh")),
                 studioSign(readMesh("assets/campus-studio-sign.mesh")), studioColumns(readMesh("assets/campus-studio-columns.mesh")),
                 zhiliGlass(readMesh("assets/campus-zhili-glass.mesh")), zhiliFrame(readMesh("assets/campus-zhili-frame.mesh")),
                 zhiliSide(readMesh("assets/campus-zhili-side.mesh")),
                 zhiliAShell(readMesh("assets/campus-zhili-a-shell.mesh")),
                 zhiliAGlass(readMesh("assets/campus-zhili-a-glass.mesh")),
                 zhiliAFrame(readMesh("assets/campus-zhili-a-frame.mesh")),
                 zhiliASign(readMesh("assets/campus-zhili-a-sign.mesh")),
                 zhiliHighWalkways(readMesh("assets/campus-zhili-high-walkways.mesh")),
                 zhiliHighRails(readMesh("assets/campus-zhili-high-walkway-rails.mesh")),
                 zhiliCrown(readMesh("assets/campus-zhili-crown.mesh")),
                 zhiliCrownGlass(readMesh("assets/campus-zhili-crown-glass.mesh")),
                 zhiliCrownFrame(readMesh("assets/campus-zhili-crown-frame.mesh")),
                 huicuiShell(readMesh(wuyuzhangMesh("campus-huicui-shell.mesh",huiyiMesh("campus-huicui-shell.mesh",huicuiMesh("campus-huicui-shell.mesh",huiyuMesh("campus-huicui-shell.mesh","assets/campus-huicui-shell.mesh")))),wuyuzhangInstalled())),
                 huicuiGlass(readMesh(wuyuzhangMesh("campus-huicui-glass.mesh",huiyiMesh("campus-huicui-glass.mesh",huicuiMesh("campus-huicui-glass.mesh",huiyuMesh("campus-huicui-glass.mesh","assets/campus-huicui-glass.mesh")))),wuyuzhangInstalled())),
                 huicuiUpper(readMesh("assets/campus-huicui-upper.mesh")), huicuiStage(readMesh("assets/campus-huicui-stage.mesh")),
                 huicuiFrames(readMesh(huiyiMesh("campus-huicui-frames.mesh",huicuiMesh("campus-huicui-frames.mesh",huiyuMesh("campus-huicui-frames.mesh","assets/campus-huicui-frames.mesh"))),huiyiInstalled())),
                 huicuiSkylights(readMesh(huiyiMesh("campus-huicui-skylights.mesh",huicuiMesh("campus-huicui-skylights.mesh","assets/campus-huicui-skylights.mesh")),huiyiInstalled())),
                 huiyiBanks(huiyiInstalled() ? readMesh(std::string(huiyiRuntime)+"bank-returns.mesh") : std::vector<Vertex>()),
                 southDeckJoin(southCampusInstalled() ? readMesh(std::string(southCampusRuntime)+"baseline_grade_deck_connector.mesh") : std::vector<Vertex>()),
                 southDeckFascia(southCampusInstalled() ? readMesh(std::string(southCampusRuntime)+"short_gap_concrete_fascia.mesh") : std::vector<Vertex>()),
                 southDeckRail(southCampusInstalled() ? readMesh(std::string(southCampusRuntime)+"short_gap_railing.mesh") : std::vector<Vertex>()),
                 crossingAprons(roadDetailInstalled() ? readMesh(std::string(roadDetailRuntime)+"crossing-aprons.mesh") : std::vector<Vertex>()),
                 crossingWarning(roadDetailInstalled() ? readMesh(std::string(roadDetailRuntime)+"crossing-warning.mesh") : std::vector<Vertex>()),
                 crossingDomes(roadDetailInstalled() ? readMesh(std::string(roadDetailRuntime)+"crossing-domes.mesh") : std::vector<Vertex>()),
                 zhichengRoad(zhichengRoadInstalled() ? readMesh(std::string(zhichengRoadRuntime)+"road-surface.mesh") : std::vector<Vertex>()),
                 zhichengMarkings(zhichengRoadInstalled() ? readMesh(std::string(zhichengRoadRuntime)+"road-markings.mesh") : std::vector<Vertex>()),
                 zhichengSidewalk(zhichengRoadInstalled() ? readMesh(std::string(zhichengRoadRuntime)+"sidewalk.mesh") : std::vector<Vertex>()),
                 zhichengVerge(zhichengRoadInstalled() ? readMesh(std::string(zhichengRoadRuntime)+"sidewalk-verge.mesh") : std::vector<Vertex>()),
                 huiziShell(readMesh("assets/campus-huizi-shell.mesh")), huiziGround(readMesh("assets/campus-huizi-ground.mesh")),
                 huiziCanopy(readMesh("assets/campus-huizi-canopy.mesh")), huiziPaving(readMesh("assets/campus-huizi-paving.mesh")),
                 huiziRoof(readMesh("assets/campus-huizi-roof.mesh")), huiziEquipment(readMesh("assets/campus-huizi-equipment.mesh")),
                 huiyuanShell(readMesh("assets/campus-huiyuan-shell.mesh")), huiyuanGround(readMesh("assets/campus-huiyuan-ground.mesh")),
                 huiyuanSign(readMesh("assets/campus-huiyuan-sign.mesh")), huiyuanMotto(readMesh("assets/campus-huiyuan-motto.mesh")),
                 huiyuanPaving(readMesh("assets/campus-huiyuan-paving.mesh")), huiyuanPlanting(readMesh("assets/campus-huiyuan-planting.mesh")),
                 huiyuanEntryRoof(readMesh("assets/campus-huiyuan-entry-roof.mesh")),
                 yanhuiRoof(readMesh("assets/campus-yanhui-roof.mesh")), yanhuiUnder(readMesh("assets/campus-yanhui-under.mesh")),
                 yanhuiSteel(readMesh("assets/campus-yanhui-steel.mesh")), yanhuiStone(readMesh("assets/campus-yanhui-stone.mesh")),
                 yanhuiFloor(readMesh("assets/campus-yanhui-floor.mesh")), yanhuiSeats(readMesh("assets/campus-yanhui-seats.mesh")),
                 yanhuiSeatDetail(readMesh("assets/campus-yanhui-seat-detail.mesh")),
                 yanhuiStage(readMesh("assets/campus-yanhui-stage.mesh")), yanhuiScreen(readMesh("assets/campus-yanhui-screen.mesh")),
                 yanhuiSteps(readMesh("assets/campus-yanhui-steps.mesh")), yanhuiSeams(readMesh("assets/campus-yanhui-seams.mesh")),
                 yanhuiPineTrunks(readMesh("assets/campus-yanhui-pine-trunks.mesh")), yanhuiPineCrowns(readMesh("assets/campus-yanhui-pine-crowns.mesh")),
                 huixingSteps(readMesh("assets/campus-huixing-steps.mesh")),
                 huixingEntryPaving(readMesh("assets/campus-huixing-entry-paving.mesh")),
                 huixingHedges(readMesh("assets/campus-huixing-hedges.mesh")),
                 stoneShell(readMesh(stonePlazaMesh("campus-stone-shell.mesh","assets/campus-stone-shell.mesh"))),
                 stoneFlat(readMesh(stonePlazaMesh("campus-stone-flat.mesh","assets/campus-stone-flat.mesh"))),
                 stonePlaza(readMesh("assets/campus-stone-plaza.mesh")), southPool(readMesh("assets/campus-south-pool.mesh")),
                 stoneCanopies(readMesh("assets/campus-stone-canopies.mesh")),
                 stoneRails(readMesh(stonePlazaMesh("campus-stone-rails.mesh","assets/campus-stone-rails.mesh"))),
                 yuanpingShell(readMesh("assets/campus-yuanping-shell.mesh")), yuanpingBase(readMesh("assets/campus-yuanping-base.mesh")),
                 yuanpingFoundation(readMesh("assets/campus-yuanping-foundation.mesh")),
                 yuanpingRoof(readMesh("assets/campus-yuanping-roof.mesh")), yuanpingTruss(readMesh("assets/campus-yuanping-truss.mesh")),
                 yuanpingRelief(readMesh("assets/campus-yuanping-relief.mesh")), yuanpingSeal(readMesh("assets/campus-yuanping-seal.mesh")),
                 yuanpingGlass(readMesh("assets/campus-yuanping-glass.mesh")), yuanpingSteps(readMesh("assets/campus-yuanping-steps.mesh")),
                 yuanpingName(readMesh("assets/campus-yuanping-name.mesh")),
                 yuanpingGarden(readMesh("assets/campus-yuanping-garden.mesh")),
                 yuanpingEntryPaving(readMesh("assets/campus-yuanping-entry-paving.mesh")),
                 beixiaShell(readMesh("assets/campus-beixia-shell.mesh")), beixiaRoof(readMesh("assets/campus-beixia-roof.mesh")),
                 beixiaFrame(readMesh("assets/campus-beixia-frame.mesh")), beixiaSeats(readMesh("assets/campus-beixia-seats.mesh")),
                 beixiaDeck(readMesh("assets/campus-beixia-deck.mesh")), beixiaLanes(readMesh("assets/campus-beixia-lanes.mesh")),
                 beixiaPractice(readMesh("assets/campus-beixia-practice.mesh")), beixiaCoping(readMesh("assets/campus-beixia-coping.mesh")),
                 beixiaUnder(readMesh("assets/campus-beixia-under.mesh")),
                 golfFloor(readMesh("assets/campus-golf-floor.mesh")), golfRoof(readMesh("assets/campus-golf-roof.mesh")),
                 golfFrame(readMesh("assets/campus-golf-frame.mesh")), golfMats(readMesh("assets/campus-golf-mats.mesh")),
                 golfSigns(readMesh("assets/campus-golf-signs.mesh")),
                 sundialFace(readMesh("assets/campus-sundial-face.mesh")), sundialStone(readMesh("assets/campus-sundial-stone.mesh")),
                 sundialPointer(readMesh("assets/campus-sundial-pointer.mesh")), timePaving(readMesh("assets/campus-time-paving.mesh")),
                 timeCurb(readMesh("assets/campus-time-curb.mesh")), timeHedges(readMesh("assets/campus-time-hedges.mesh")),
                 timeHedgeLeaves(readMesh("assets/campus-time-hedge-leaves.mesh")),
                 wallZhai(newZhaiInstalled() ? std::vector<Vertex>() : readMesh("assets/campus-wall-zhai.mesh")),
                 zhaiStone(newZhaiInstalled() ? std::vector<Vertex>() : readMesh("assets/campus-zhai-stone.mesh")),
                 zhaiPaving(readMesh("assets/campus-zhai-paving.mesh")),
                 alumniGarden(readMesh("assets/campus-alumni-garden.mesh")),
                 walking(std::move(*site.walking)), buildings(std::move(prepared)),
                 internationalApronReturns(internationalInstalled() ? readMesh(std::string(internationalRuntime)+"apron-rear-returns.mesh")
                                                                   : std::vector<Vertex>()),
                 litianEntryReturns(litianInstalled() ? readMesh(std::string(litianRuntime)+"entry-returns.mesh") : std::vector<Vertex>()),
                 eastDormGradeReturns(eastDormsInstalled() ? readMesh(std::string(eastDormRuntime)+"dorm-grade-returns.mesh") : std::vector<Vertex>()),
                 roadPaint("assets/modeling/interior-roads/paint.tsv"),
                 roadFurniture("assets/modeling/interior-roads/layers.tsv"),
                 landscape("assets/modeling/landscape/layers.tsv"),
                 gates(campusGateIndex(),{buildings.lideAsset ? "lide" : ""}),
                 qiaoyuanDorms("assets/campus-qiaoyuan-dorms.tsv",
                               {buildings.qiaoyuanOneAsset ? "qiaomu" : "",buildings.qiaoyuanOneAsset ? "qiaolin" : "",
                                buildings.qiaoyuanTwoAsset ? "qiaosen" : "",buildings.qiaoyuanTwoAsset ? "qiaoxiang" : "",
                                buildings.qiaoyuanTwoAsset ? "qiaowu" : ""}),
                 southDorms("assets/campus-south-dorms.tsv"), southSpine(southCampusMesh("campus-south-spine.tsv","assets/campus-south-spine.tsv")),
                 scene(0), depth(0), sky(0), shadowFbo(0), shadowTexture(0), groundDetail(0), shoreDistance(0), curbDistance(0), emptyVao(0), nearInstanceVbo(0), farInstanceVbo(0),
                 nearTreeCount(0), farTreeCount(0), depthPass(false), reflectionPass(false) {
        traceLoad("cpu-gpu");
        buildings.upload(buildingTextures);
        traceLoad("shaders");
        scene = loadShaderProgram("shaders/scene.vert.glsl", "shaders/scene.frag.glsl");
        depth = loadShaderProgram("shaders/depth.vert.glsl", "shaders/depth.frag.glsl");
        sceneMeshUniforms=meshUniforms(scene);
        depthMeshUniforms=meshUniforms(depth);
        sky = loadShaderProgram("shaders/sky.vert.glsl", "shaders/sky.frag.glsl");
        traceLoad("textures");
        textures.prepare();
        groundDetail=loadTexture("assets/campus-ground-detail.ppm",true);
        shoreDistance=loadTexture("assets/campus-shore-distance.ppm",true);
        curbDistance=loadTexture("assets/modeling/interior-roads/curb-distance.ppm",true);
        {
            auto canopy=treePositions;
            const auto& planted=streets::sites().trees;
            canopy.insert(canopy.end(),planted.begin(),planted.end());
            understory=makeUnderstory(canopy);
        }
        traceLoad("shadows");
        glGenBuffers(1,&nearInstanceVbo); glGenBuffers(1,&farInstanceVbo);
        Mesh* treeParts[] = {&treeBark,&treeLeaves,&nearLeafCards,&farTrunk,&farCrown,&farLeafCards};
        for (size_t i=0;i<6;++i) {
            glBindVertexArray(treeParts[i]->vao);
            glBindBuffer(GL_ARRAY_BUFFER,i<3 ? nearInstanceVbo : farInstanceVbo);
            glEnableVertexAttribArray(3); glVertexAttribPointer(3,4,GL_FLOAT,GL_FALSE,sizeof(glm::vec4),NULL);
            glVertexAttribDivisor(3,1);
        }
        glBindVertexArray(0);
        glGenVertexArrays(1, &emptyVao);
        finishArray=campusLight::createMaps();
        {
            campusLight::Lamps grid;
            lampTable=grid.upload();
            localShadows.lamps=std::move(grid.sources);
        }
        for (const auto& target : {std::make_pair(&shadowFbo,&shadowTexture),
                                   std::make_pair(&staticShadowFbo,&staticShadowTexture),
                                   std::make_pair(&wideFbo,&wideTexture)}) {
            const int size=target.first==&wideFbo?WIDE_SHADOW_SIZE:SHADOW_SIZE;
            glGenFramebuffers(1,target.first);
            glGenTextures(1,target.second); glBindTexture(GL_TEXTURE_2D,*target.second);
            glTexImage2D(GL_TEXTURE_2D,0,GL_DEPTH_COMPONENT24,size,size,0,GL_DEPTH_COMPONENT,GL_FLOAT,nullptr);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_COMPARE_MODE,GL_COMPARE_REF_TO_TEXTURE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_COMPARE_FUNC,GL_LEQUAL);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_BORDER);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_BORDER);
            const float border[] = {1,1,1,1};
            glTexParameterfv(GL_TEXTURE_2D,GL_TEXTURE_BORDER_COLOR,border);
            glBindFramebuffer(GL_FRAMEBUFFER,*target.first);
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_TEXTURE_2D,*target.second,0);
            glDrawBuffer(GL_NONE); glReadBuffer(GL_NONE);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
                throw std::runtime_error("Shadow framebuffer is incomplete");
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    ~Renderer() {
        glDeleteTextures(1, &shadowTexture);
        glDeleteTextures(1,&staticShadowTexture); glDeleteFramebuffers(1,&staticShadowFbo);
        glDeleteTextures(1,&groundDetail);
        glDeleteTextures(1,&shoreDistance);
        glDeleteTextures(1,&curbDistance);
        glDeleteTextures(1,&understory);
        glDeleteTextures(1,&lampTable);glDeleteTextures(1,&finishArray);
        glDeleteTextures(1,&wideTexture);glDeleteFramebuffers(1,&wideFbo);
        glDeleteFramebuffers(1, &shadowFbo); glDeleteVertexArrays(1, &emptyVao);
        glDeleteBuffers(1,&nearInstanceVbo); glDeleteBuffers(1,&farInstanceVbo);
        glDeleteProgram(scene); glDeleteProgram(depth); glDeleteProgram(sky);
    }

    void draw(const Mesh& mesh, const glm::mat4& model, Texture tex, const glm::vec3& color,
              const glm::vec2& repeat = glm::vec2(1), int surface = 0) {
        // 水滴的发射位置和人物的动作帧在 GPU 上变化，不能按原始小网格剔除。
        if(surface!=FOUNTAIN_DROP && tex!=AVATAR_PALETTE && !mesh.visible(model))return;
        const auto& slots=depthPass ? depthMeshUniforms : sceneMeshUniforms;
        glUniform1i(slots.instancing,0);
        glUniformMatrix4fv(slots.model,1,GL_FALSE,glm::value_ptr(model));
        const int cutout=tex==SPORTS_FENCE || tex==ZHIYUAN_WORDS || tex==QIAOYUAN_GARDEN_WORDS ? 2 :
                         tex==TREE_LEAVES || tex==TREE_CANOPY || tex==TREE_CLUSTER ? 1 : 0;
        glUniform1i(slots.cutout,cutout);
        if (!depthPass || cutout) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D,textures[tex]);
        }
        if (!depthPass) {
            if (surface==0 && tex==CAMPUS_SIDEWALK) surface=WALKWAY_FINISH;
            if (surface==0 && tex==GLASS) surface=FACADE_GLASS;
            if (surface==0 && tex==TREE_BARK) surface=BARK_FINISH;
            if (surface==0 && tex==CONCRETE) surface=MINERAL_WALL;
            if (surface==0 && tex==STONE) surface=CUT_STONE;
            if (surface==0 && (tex==FACADE_CREAM || tex==FACADE_RED || tex==FACADE_STRIP ||
                tex==FACADE_ZHAI || tex==FACADE_PERFORATED)) surface=WINDOW_TILE;
            if (surface==0 && tex==DUJUAN_BOARDWALK) surface=HARDWOOD;
            glUniform3fv(slots.color,1,glm::value_ptr(color));
            glUniform2fv(slots.scale,1,glm::value_ptr(repeat));
            glUniform1i(slots.surface,surface);
        }
        mesh.draw();
    }

    void prepareTrees(const glm::vec3& eye,const glm::mat4& viewProjection) {
        if (treesPrepared && treeEye==eye && treeView==viewProjection) return;
        // 按当前绘制通道提取六个裁剪面。阴影和镜像分别裁剪，保留主相机背后的投影物。
        const glm::mat4 rows=glm::transpose(viewProjection);
        glm::vec4 planes[6];
        for (int j=0;j<6;++j) {
            const glm::vec4 p=rows[3]+rows[j/2]*(j%2==0 ? 1.f : -1.f);
            planes[j]=p/glm::length(glm::vec3(p));
        }
        std::vector<glm::vec4> nearTrees, farTrees;
        nearTrees.reserve(treePositions.size()); farTrees.reserve(treePositions.size());
        for (size_t i=0;i<treePositions.size();++i) {
            glm::vec3 p(treePositions[i]);
            const float scale=treePositions[i].w;
            const glm::vec4 center(p.x,p.y+4.7f*scale,p.z,1);
            bool visible=true;
            for (const auto& plane:planes) {
                if (glm::dot(plane,center)< -9.f*scale) { visible=false; break; }
            }
            if (!visible) continue;
            if (glm::dot(p-eye,p-eye)<140.0f*140.0f) nearTrees.push_back(treePositions[i]);
            else farTrees.push_back(treePositions[i]);
        }
        nearTreeCount=static_cast<GLsizei>(nearTrees.size());
        farTreeCount=static_cast<GLsizei>(farTrees.size());
        glBindBuffer(GL_ARRAY_BUFFER,nearInstanceVbo);
        glBufferData(GL_ARRAY_BUFFER,nearTrees.size()*sizeof(glm::vec4),nearTrees.empty() ? NULL : &nearTrees[0],GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ARRAY_BUFFER,farInstanceVbo);
        glBufferData(GL_ARRAY_BUFFER,farTrees.size()*sizeof(glm::vec4),farTrees.empty() ? NULL : &farTrees[0],GL_DYNAMIC_DRAW);
        treeView=viewProjection; treeEye=eye;
        treesPrepared=true;
    }

    void trees() {
        const auto& slots=depthPass ? depthMeshUniforms : sceneMeshUniforms;
        glUniform1i(slots.instancing,1);
        glm::mat4 identity(1.0f);
        glUniformMatrix4fv(slots.model,1,GL_FALSE,glm::value_ptr(identity));
        const Mesh* parts[] = {&treeBark,&treeLeaves,&nearLeafCards,&farTrunk,&farCrown,&farLeafCards};
        const Texture materials[] = {TREE_BARK,TREE_CLUSTER,TREE_CLUSTER,TREE_BARK,TREE_CLUSTER,TREE_CLUSTER};
        for (int i=0;i<6;++i) {
            GLsizei count=i<3 ? nearTreeCount : farTreeCount;
            if (!count) continue;
            glUniform1i(slots.cutout,materials[i]==TREE_CLUSTER ? 1 : 0);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D,textures[materials[i]]);
            if (!depthPass) {
                if (materials[i]==TREE_BARK) glUniform3f(slots.color,.69f,.93f,1.04f);
                else glUniform3f(slots.color,.82f,.86f,.77f);
                glUniform2f(slots.scale,1,1);
                glUniform1i(slots.surface,materials[i]==TREE_BARK ? BARK_FINISH : 2);
            }
            glBindVertexArray(parts[i]->vao);
            glDrawArraysInstanced(GL_TRIANGLES,0,parts[i]->count,count);
        }
        glUniform1i(slots.instancing,0);
    }
};
