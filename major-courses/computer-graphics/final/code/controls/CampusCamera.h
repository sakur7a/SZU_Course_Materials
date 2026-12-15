#pragma once
#include "CampusClock.h"
// 场景状态、初始机位、移动和物体动画。地图只在选点时调用复位函数。
struct State {
    float yaw, pitch, speed, armillaryAngle, busDistance, swanTime, kaifengDoor;
    float lideAngle,lideMaxAngle;
    glm::vec3 position;
    bool dragging, shadows, groundFollow, busFollow, busAuto, swanFollow, swansActive, kaifengDoorOpen,placeNames;
    bool lideAvailable,lideLowered;
    AvatarMotion motion;
    bool avatar=false, avatarPlaced=false;
    float avatarYaw=0, idleTime=0, gaitPhase=0, walkBlend=0;
    float avatarCameraY=0, avatarDistance=4.3f;
    bool contactShading=true,finishTextures=true,metalProbe=true,lampShadows=true;
    bool lakeLens=false,hideForLake=false,mirrorLake=true;
    float fov=52.f;
    CampusClock clock;
    int gateSelection;
    double lastX, lastY;
    State() : yaw(-90), pitch(0), speed(45), armillaryAngle(0), busDistance(20), swanTime(0), kaifengDoor(0),lideAngle(0),lideMaxAngle(0),
              position(0,80,300), dragging(false), shadows(true), groundFollow(false), busFollow(false), busAuto(false), swanFollow(false), swansActive(true), kaifengDoorOpen(false),placeNames(true),lideAvailable(false),lideLowered(false),gateSelection(-1), lastX(0), lastY(0) {}
};

// 键盘和底栏共用切换逻辑，避免从空中进入另一个模式后仍保留跳跃状态。
inline void setCameraMode(State& s,int mode){
    if(s.motion.airborne)s.position.y=s.motion.support+AvatarMotion::eyeHeight();
    s.motion=AvatarMotion{};
    s.avatarPlaced=s.dragging=false;
    s.avatar=mode==2;
    s.groundFollow=mode==1;
    s.busFollow=s.swanFollow=false;
}
inline void togglePlaceNames(State& s){
    s.placeNames=s.hideForLake || !s.placeNames;
    s.hideForLake=false;
}

glm::vec3 cameraDirection(const State& s) {
    float y = glm::radians(s.yaw), p = glm::radians(s.pitch);
    return glm::normalize(glm::vec3(cos(y)*cos(p), sin(p), sin(y)*cos(p)));
}

void aimCamera(State& s, glm::vec3 eye, glm::vec3 target) {
    s.position = eye;
    glm::vec3 direction = glm::normalize(target - eye);
    s.yaw = glm::degrees(std::atan2(direction.z, direction.x));
    s.pitch = glm::degrees(std::asin(glm::clamp(direction.y, -1.0f, 1.0f)));
}

void beginAvatarVisit(State& s) {
    // 东侧横道的步道端头，面向对侧坡道。
    aimCamera(s,{291.6624f,17.0684f,-68.6181f},{296.0f,17.0684f,-74.6f});
}

const char* campusGateIndex() {
    const char* detailed="assets/modeling/gate-details/campus-gates.tsv";
    return campus::exists(detailed) ? detailed : "assets/campus-gates.tsv";
}

const std::vector<GateView>& campusGateViews() {
    static const std::vector<GateView> views=readGateViews(campusGateIndex());
    return views;
}

void selectGateView(State& s,int index) {
    const std::vector<GateView>& views=campusGateViews();
    if (views.empty()) throw std::runtime_error("Campus gate views are missing");
    s.gateSelection=(index%static_cast<int>(views.size())+static_cast<int>(views.size()))%static_cast<int>(views.size());
    const GateView& gate=views[s.gateSelection];
    s.motion=AvatarMotion{}; s.avatarPlaced=false;
    s.avatar=false;s.groundFollow=false;s.busFollow=false;s.swanFollow=false;s.speed=10;
    aimCamera(s,gate.eye,gate.target);std::cout<<gate.name<<"\n";
}

void resetView(State& s, int view) {
    // 预设机位共用可自由移动的相机，坐标单位约为米。
    s.motion=AvatarMotion{}; s.avatarPlaced=false;
    s.groundFollow = false;
    s.avatar = false;
    s.busFollow = false;
    s.swanFollow = false;
    s.lakeLens=view==WENSHAN_EVENING_VIEW;
    s.hideForLake=isEveningView(view);
    s.fov=s.lakeLens?45.54f:52.f;
    // 依照用户南区照片中的屋角、连桥、白石路一侧横道与雨棚标高拟合镜头。
    // 长焦用于观察致理楼中庭，全部机位仍可自由行走、旋转和更换光照。
    if(view==ZHILI_AVENUE_NIGHT){
        s.position={172.64f,3.951f,431.73f};s.yaw=-13.37f;s.pitch=7.1f;s.speed=6.f;s.fov=77.56f;
    }else if(view==ZHILI_COURT_NIGHT){
        s.position={174.18f,4.03f,428.16f};s.yaw=6.49f;s.pitch=4.51f;s.speed=3.6f;s.fov=22.93f;
    }else if(view==ZHIYUAN_CANOPY_NIGHT){
        s.position={230.18f,3.85f,402.93f};s.yaw=-164.3f;s.pitch=5.87f;s.speed=5.f;s.fov=54.2f;
    }
    if(s.lakeLens){
        // 南岸对照视角。相机位置、镜头与仰角由台阶和楼群相对位置估计。
        s.position={-299.0f,11.16f,259.25f};
        s.yaw=-148.56f;s.pitch=4.45f;s.speed=4.f;
    }
    if (view == 1) { aimCamera(s,{-650,2100,680},{-20,10,30}); s.speed = 170; }
    if (view == TIANREN_AXIS_VIEW) { aimCamera(s,{-114.4f,31.2f,-66.1f},{-108,20.1f,36}); s.speed = 7; }
    if (view == WENSHAN_GARDEN_VIEW) { aimCamera(s,{-391,14,200},{-378,10,187}); s.speed = 6; }
    // 地图和校内道路验收共用同一套世界坐标。
    if (view == LAKE_ROAD_VIEW) { aimCamera(s,{-151,18.9f,174},{-134,17,159}); s.speed = 8; }
    if (view == NORTH_ROAD_VIEW) { aimCamera(s,{287.3f,21.7f,-646},{288.7f,18,-599}); s.speed = 9; }
    if (view == DORM_CROSSING_VIEW) { aimCamera(s,{503.2f,5.4f,298},{507.5f,2,284}); s.speed = 6; }
    if (view == FOUNTAIN_VIEW) { aimCamera(s,{-111.15f,20.17f,25.65f},{-108.f,20.71f,36.f}); s.speed=6; }
    // 沿街视角由地图分类选择，漫游快捷键只控制动作和显示。
    if (view==EAST_HALLS_VIEW) { aimCamera(s,{262,14.61f,-43.1f},{215,21.693f,-45});s.speed=6; }
    if (view==XIYUAN_STREET_VIEW) { aimCamera(s,{-425.8f,18.013f,566},{-431,22.382f,529});s.speed=6; }
    if (view==CANTEEN_WALK_VIEW) { aimCamera(s,{388,5.392f,300},{421,8.1f,277});s.speed=6; }
    if (view==CYCLE_RACK_VIEW) { aimCamera(s,{205.2f,3.86f,654.12f},{214.1f,3.32f,657.46f});s.speed=4; }
    if (view==L4_WALK_VIEW) { aimCamera(s,{188,4.3f,633},{224,7.4f,621});s.speed=6; }
    if (view == 2) { aimCamera(s,{-90,74,110},{-114,28,-45}); s.speed = 32; }
    if (view == 3) { aimCamera(s,{395,190,-700},{420,12,-405}); s.speed = 60; }
    if (view == 4) { aimCamera(s,{650,235,835},{290,25,430}); s.speed = 70; }
    if (view == 5) { aimCamera(s,{95,135,-165},{-12,64,-300}); s.speed = 45; }
    if (view == 6) { aimCamera(s,{-440,105,380},{-300,10,205}); s.speed = 40; }
    if (view == 7) { aimCamera(s,{100,60,425},{185,10,340}); s.speed = 28; }
    if (view == 8) { aimCamera(s,{525,100,70},{410,13,135}); s.speed = 36; }
    if (view == 9) { aimCamera(s,{85,95,-500},{205,18,-375}); s.speed = 36; }
    if (view == 10) { aimCamera(s,{-100,85,840},{12,28,715}); s.speed = 30; }
    if (view == 11) { aimCamera(s,{-390,115,-395},{-175,25,-545}); s.speed = 36; }
    if (view == 12) { aimCamera(s,{240,105,830},{124,34,751}); s.speed = 30; }
    if (view == 13) { aimCamera(s,{25,60,-80},{-42,22,-156}); s.speed = 25; }
    if (view == 14) { aimCamera(s,{-360,85,-180},{-257,34,-126}); s.speed = 25; }
    if (view == 15) { aimCamera(s,{80,75,-170},{172,14,-247}); s.speed = 25; }
    if (view == 16) { aimCamera(s,{30,60,325},{140,9,247}); s.speed = 25; }
    if (view == 17) { aimCamera(s,{80,70,-625},{166,15,-556}); s.speed = 25; }
    if (view == 18) { aimCamera(s,{325,72,275},{435,26,348}); s.speed = 25; }
    if (view == 19) { aimCamera(s,{-40,85,630},{105,20,550}); s.speed = 25; }
    if (view == 20) { aimCamera(s,{-280,41,-22},{-243,25,-49}); s.speed = 18; }
    if (view == 21) { aimCamera(s,{-510,145,690},{-330,38,577}); s.speed = 35; }
    if (view == 22) { aimCamera(s,{430,115,-80},{310,35,-185}); s.speed = 30; }
    if (view == 23) { aimCamera(s,{-443,20.5f,-54},{-410,23.5f,-54}); s.speed = 12; }
    if (view == 24) { aimCamera(s,{328,35,-375},{291,18,-400}); s.speed = 18; }
    if (view == 25) { aimCamera(s,{-102,36,-14},{-123,33,-84}); s.speed = 18; }
    if (view == 26) { aimCamera(s,{54,72,188},{123,15,105}); s.speed = 22; }
    if (view == 27) { aimCamera(s,{222,52,137},{165,13,75}); s.speed = 20; }
    if (view == 28) { aimCamera(s,{-90,39,-496},{-130,39,-520}); s.speed = 18; }
    if (view == 29) { aimCamera(s,{438,8,125},{413,10,139}); s.speed = 18; }
    if (view == 30) { aimCamera(s,{168,10.2f,324},{205,10.2f,361}); s.speed = 12; }
    if (view == 31) { aimCamera(s,{409.4f,14.4f,138},{382,14.4f,85}); s.speed = 12; }
    if (view == 32) { aimCamera(s,{-110,115,-465},{-12,70,-300}); s.speed = 24; }
    if (view == 33) { aimCamera(s,{-345,14.5f,225},{-377,10.0f,190}); s.speed = 12; }
    if (view == 34) { aimCamera(s,{-262,14.0f,192},{-231,10.0f,211}); s.speed = 12; }
    if (view == 35) { aimCamera(s,{-90,40,58},{-69.5f,32,129.8f}); s.speed = 18; }
    if (view == 36) { aimCamera(s,{187,55,270},{313,22,349}); s.speed = 22; }
    if (view == 37) { aimCamera(s,{405,19,325},{333,21,318}); s.speed = 14; }
    if (view == 38) { aimCamera(s,{288,8.0f,328},{305,23,344}); s.speed = 12; }
    if (view == 39) { aimCamera(s,{325,72,275},{435,26,348}); s.speed = 20; }
    if (view == 40) { aimCamera(s,{350,40,318},{403,16,371}); s.speed = 14; }
    if (view == 41) { aimCamera(s,{380,16,333},{404,11,372}); s.speed = 12; }
    if (view == 42) { aimCamera(s,{275,75,400},{382,24,458}); s.speed = 20; }
    if (view == 43) { aimCamera(s,{380,22,320},{392,27,390}); s.speed = 14; }
    if (view == 44) { aimCamera(s,{393,6,335},{372,9,370}); s.speed = 12; }
    if (view == 45) { aimCamera(s,{423,5,378},{401,8,400}); s.speed = 12; }
    if (view == 46) { aimCamera(s,{220,155,-490},{50,35,-640}); s.speed = 28; }
    if (view == 47) { aimCamera(s,{-105,130,-790},{50,35,-640}); s.speed = 28; }
    if (view == 48) { aimCamera(s,{52,30,-720},{52,36,-660}); s.speed = 14; }
    if (view == 49) { aimCamera(s,{270,72,-520},{195,38,-650}); s.speed = 22; }
    if (view == 50) { aimCamera(s,{-103,90,18},{-126,38,-100}); s.speed = 24; }
    if (view == 51) { aimCamera(s,{-165,43,-50},{-163,35,-78}); s.speed = 14; }
    if (view == 52) { aimCamera(s,{-75,43,-58},{-84,35,-94}); s.speed = 14; }
    if (view == 53) { aimCamera(s,{52,145,95},{-20,31,-40}); s.speed = 25; }
    if (view == 54) { aimCamera(s,{-43,28.7f,25},{-16,29.7f,15}); s.speed = 14; }
    if (view == 55) { aimCamera(s,{-239,33,-42},{-219,31,-24}); s.speed = 14; }
    if (view == 56) { aimCamera(s,{-220.6f,29.4f,-24},{-221.1f,29.5f,-27.2f}); s.speed = 8; }
    if (view == 57) { aimCamera(s,{-244,31,-70},{-256,36,-126}); s.speed = 14; }
    if (view == 58) { aimCamera(s,{-253.5f,34,-110},{-260.6f,33.5f,-145}); s.speed = 12; }
    if (view == 59) { aimCamera(s,{439.7f,11.2f,213.3f},{438.6f,12.4f,204.7f}); s.speed = 10; }
    if (view == 60) { aimCamera(s,{434.7f,17.5f,179.0f},{409,17.8f,138}); s.speed = 12; }
    if (view == 61) { aimCamera(s,{297,23,-401},{243,24,-385}); s.speed = 12; }
    if (view == 62) { aimCamera(s,{140,24,-531},{204,21,-469}); s.speed = 14; }
    if (view == 63) { aimCamera(s,{285,120,-490},{442,22,-626}); s.speed = 25; }
    if (view == 64) { aimCamera(s,{369.3f,23.3f,-682.1f},{445,21,-617}); s.speed = 12; }
    if (view == 65) { aimCamera(s,{405,90,-375},{545,56,-493}); s.speed = 22; }
    if (view == 66) { aimCamera(s,{422,12.3f,-404},{346,18,-404}); s.speed = 14; }
    if (view == 67) { aimCamera(s,{285,24.7f,-700},{297,23.4f,-678}); s.speed = 10; }
    if (view == 68) { aimCamera(s,{245,82,-770},{289,20,-655}); s.speed = 22; }
    if (view == 69) { aimCamera(s,{151,4.0f,353},{137,3.3f,337}); s.speed = 10; }
    if (view == 70) { aimCamera(s,{184,4.0f,386},{204,3.3f,406}); s.speed = 10; }
    if (view == 71) { aimCamera(s,{201,4.1f,411},{210,3.1f,421.5f}); s.speed = 10; }
    if (view == 72) { aimCamera(s,{110,95,500},{237,14,592}); s.speed = 24; }
    if (view == 73) { aimCamera(s,{222,4.0f,590},{241,12,603}); s.speed = 10; }
    if (view == 74) { aimCamera(s,{217,75,473},{317,24,522}); s.speed = 20; }
    if (view == 75) { aimCamera(s,{266,4.0f,539},{277.5f,5,525.5f}); s.speed = 10; }
    if (view == 76) { aimCamera(s,{389,30,555},{344,15,512}); s.speed = 12; }
    if (view == 77) { aimCamera(s,{115,42,608},{207,10,687}); s.speed = 16; }
    if (view == 78) { aimCamera(s,{145,5,640},{190,10,673}); s.speed = 10; }
    if (view == 79) { aimCamera(s,{422,12,215},{435,9,236}); s.speed = 10; }
    if (view == 80) { aimCamera(s,{409,13,311},{410,8.5f,278}); s.speed = 10; }
    if (view == 81) { aimCamera(s,{288,19.8f,-590},{286,23.8f,-680}); s.speed = 12; }
    if (view == 82) { aimCamera(s,{-104.8f,24.8f,374.4f},{-103.9f,27.2f,354.5f}); s.speed = 8; }
    if (view == 83) { aimCamera(s,{-149.7f,16.0f,167.5f},{-160.8f,19.7f,184.1f}); s.speed = 10; }
    if (view == 84) { aimCamera(s,{-293,14.8f,523},{-270,14.0f,538}); s.speed = 8; }
    if (view == 85) { aimCamera(s,{-425,20.1f,519},{-431,17.8f,556}); s.speed = 8; }
    if (view == 86) { aimCamera(s,{-280,14.1f,516},{-275,14.0f,502}); s.speed = 8; }
    if (view == 87) { aimCamera(s,{-425,16.5f,590},{-419,16.3f,592}); s.speed = 8; }
    if (view == 88) { aimCamera(s,{-426,18.8f,606},{-426,16.5f,586}); s.speed = 8; }
    if (view == 89) { aimCamera(s,{-423.5f,20.0f,527},{-433,20.1f,527}); s.speed = 8; }
    if (view == 90) { aimCamera(s,{-423.5f,18.5f,552.5f},{-433,18.7f,558}); s.speed = 8; }
    if (view == 91) { aimCamera(s,{-246.4f,26.7f,-1.5f},{-247.1f,27.0f,-8}); s.speed = 8; }
    if (view == 92) { aimCamera(s,{-136.0f,18.2f,117.0f},{-142.7f,16.5f,109.5f}); s.speed = 8; }
    if (view == 93) { aimCamera(s,{-282.3f,18.4f,354.0f},{-290.0f,17.4f,350.0f}); s.speed = 8; }
    if (view == 94) { aimCamera(s,{-297.5f,18.9f,346.0f},{-290.0f,17.5f,350.0f}); s.speed = 8; }
    if (view == 95) { aimCamera(s,{-269.1f,11.2f,180.2f},{-263.1f,9.6f,180.7f}); s.speed = 8; s.swanFollow = true; }
    if (view == 96) { aimCamera(s,{-590.0f,28.5f,546.0f},{-595.0f,20.0f,501.0f}); s.speed = 14; }
    if (view == 97) { aimCamera(s,{-597.8f,15.5f,517.0f},{-600.5f,15.7f,503.8f}); s.speed = 6; }
    if (view == 98) { aimCamera(s,{230,3.8f,634},{175,3.8f,635}); s.speed = 8; }
    if (view == 99) { aimCamera(s,{71.0f,20.8f,31.0f},{76.0f,15.2f,65.0f}); s.speed = 8; }
    if (view == 100) { aimCamera(s,{161,18.4f,-524},{128,23,-527}); s.speed = 8; }
    if (view == 101) { aimCamera(s,{-426,25.1f,-137},{-423,28,-170}); s.speed = 8; }
    if (view == 102) { aimCamera(s,{-329,23.3f,-39.5f},{-278,27.8f,-38.8f}); s.speed = 8; }
    if (view == 103) { aimCamera(s,{-269,29.6f,-65.5f},{-327,22.0f,-66}); s.speed = 8; }
    if (view == 104) { aimCamera(s,{511,4.0f,245.3f},{532.4f,5.5f,229.8f}); s.speed = 8; }
    if (view == 105) { aimCamera(s,{235,17.4f,-44.8f},{272,12.8f,-42.5f}); s.speed = 8; }
    if (view == 106) { aimCamera(s,{508.4f,15.5f,-484.2f},{501.0f,18.5f,-508}); s.speed = 8; }
    if (view == 107) { aimCamera(s,{-276,25.4f,-608.8f},{-251,30,-608.8f}); s.speed = 8; }
    if (view == 108) { aimCamera(s,{-276,33,-332},{-303,29.5f,-305}); s.speed = 8; }
    if (view == 109) { aimCamera(s,{223.8f,15.1f,-435.3f},{185.5f,12.5f,-423.7f}); s.speed = 8; }
    if (view == 110) { aimCamera(s,{-359,31,-111.7f},{-399,22,-90.4f}); s.speed = 8; }
    if (view == 111) { aimCamera(s,{-407,23,-92},{-370,29,-98}); s.speed = 8; }
    if (view == 112) { aimCamera(s,{430,225,650},{210,12,470}); s.speed = 55; }
    if (view == 113) { aimCamera(s,{-760,210,730},{-440,25,540}); s.speed = 45; }
    if (view == 114) { aimCamera(s,{-490,110,670},{-310,45,565}); s.speed = 22; }
    if (view == 115) { aimCamera(s,{415,85,175},{565,25,230}); s.speed = 22; }
    if (view>=116 && view<=118) {
        // 高架入口视角随模型中的实际桥面高程生成，避免维护另一套硬编码高度。
        static const std::vector<GateView> entrances=readGateViews("assets/campus-south-dorms.tsv");
        if (entrances.size()!=3) throw std::runtime_error("Missing south dormitory skywalk views");
        const GateView& entrance=entrances[view-116];
        aimCamera(s,entrance.eye,entrance.target);s.speed=8;
    }
    if (view == SOUTH_SPINE_VIEW) { aimCamera(s,{317,5.81f,397},{367,5.4f,336}); s.speed = 8; }
    if (view == NEW_ZHAI_ARCADE_VIEW) { aimCamera(s,{345.6f,25.0f,-228.6f},{332,26.2f,-205}); s.speed = 7; }
    if (view == ZHOUNAN_ZHAI_VIEW) { aimCamera(s,{282.5f,15.0f,-48.5f},{294,11.7f,-58.8f}); s.speed = 5; }
    if (view == ZHOUNAN_ZHAI_INSIDE_VIEW) { aimCamera(s,{301.3f,13.03f,-61},{290,12.1f,-58.5f}); s.speed = 5; }
    if (view == ZHAI_ROADSIDE_STAIR_VIEW) { aimCamera(s,{381.5f,22.4f,-176.3f},{358.3f,19.1f,-185.6f}); s.speed = 7; }
}

// 同一自由相机沿朝向平面移动，Q/E 控制高度。
void moveCamera(State& s, float distance, bool w, bool a, bool back, bool d, bool down, bool up) {
    float angle=glm::radians(s.yaw);
    glm::vec3 forward(cos(angle),0,sin(angle)), right(-sin(angle),0,cos(angle));
    s.position += forward*distance*float(int(w)-int(back));
    s.position += right*distance*float(int(d)-int(a));
    s.position.y += distance*float(int(up)-int(down));
}

void updateObjects(State& s, float dt, bool left, bool right, bool busLeft, bool busRight, float routeLength) {
    if (s.swansActive) s.swanTime += dt;
    float target=s.kaifengDoorOpen ? 1.0f : 0.0f;
    s.kaifengDoor += glm::clamp(target-s.kaifengDoor,-1.25f*dt,1.25f*dt);
    s.armillaryAngle += 55.0f * dt * (int(right) - int(left));
    int direction=int(busRight)-int(busLeft);
    if (!direction && s.busAuto) direction=1;
    s.busDistance = glm::clamp(s.busDistance + 8.0f * dt * direction, 0.0f, routeLength);
    if (s.busAuto && s.busDistance >= routeLength) s.busAuto=false;
}
