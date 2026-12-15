#include <glad/glad.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/quaternion.hpp>

#include "Shader.h"
#include "runtime/CampusFiles.h"
#include "runtime/CampusGeometry.h"
#include <chrono>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace {
// 设置 CAMPUS_LOAD_TRACE=1 时输出从进程入口计时的各个里程碑，普通运行无额外同步。
using StartupClock=std::chrono::steady_clock;
const auto startupBegin=StartupClock::now();
void traceLoad(const char* step) {
    static const bool enabled=std::getenv("CAMPUS_LOAD_TRACE")!=nullptr;
    if (enabled) {
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(StartupClock::now()-startupBegin);
        std::cout<<"Campus load "<<step<<" "<<us.count()<<" us\n"<<std::flush;
    }
}
const float PI = 3.14159265358979323846f;
const int SHADOW_SIZE = 2048;
const int WIDE_SHADOW_SIZE = 4096;
const int SOUTH_SPINE_VIEW = 119;
const int NEW_ZHAI_ARCADE_VIEW = 120;
const int ZHOUNAN_ZHAI_VIEW = 121;
const int ZHOUNAN_ZHAI_INSIDE_VIEW = 122;
const int ZHAI_ROADSIDE_STAIR_VIEW = 123;
const int TIANREN_AXIS_VIEW = 124;
const int WENSHAN_GARDEN_VIEW = 125;
const int LAKE_ROAD_VIEW = 126;
const int NORTH_ROAD_VIEW = 127;
const int DORM_CROSSING_VIEW = 128;
const int FOUNTAIN_VIEW = 129;
const int EAST_HALLS_VIEW=130, XIYUAN_STREET_VIEW=131, CANTEEN_WALK_VIEW=132, L4_WALK_VIEW=133;
const int CYCLE_RACK_VIEW=134;
const int WENSHAN_EVENING_VIEW=135;
const int ZHILI_AVENUE_NIGHT=136, ZHILI_COURT_NIGHT=137, ZHIYUAN_CANOPY_NIGHT=138;
const int LAST_CAMPUS_VIEW=ZHIYUAN_CANOPY_NIGHT;
inline bool isEveningView(int id){
    return id==WENSHAN_EVENING_VIEW || (id>=ZHILI_AVENUE_NIGHT && id<=ZHIYUAN_CANOPY_NIGHT);
}

// 同一批渲染类型在下列模块中共享。涉及磁盘、并发与网格压缩的部分独立编译。
#include "scene/CampusShapes.h"

// 只在主线程初始化场景的阶段设置，批量装载网格时分段处理窗口事件。
thread_local std::function<void()> campusLoadingTick;

// 读取离线转换后的三角形网格，顶点包含位置、法线及纹理坐标。
std::vector<Vertex> readMesh(const std::string& path, bool allowEmpty = false) {
    if(campusLoadingTick)campusLoadingTick();
    return campus::readVertices(path,allowEmpty);
}

#include "render/Visibility.h"
#include "render/CampusMesh.h"
#include "CampusAvatar.h"
#include "scene/CampusFountain.h"
#include "scene/CampusLawn.h"
#include "render/LakeSurface.h"
#include "render/CampusTextures.h"

enum SurfaceFinish { TRANSLUCENT_GLASS=3, MAPPED_GROUND=6, LAWN_FINISH=7, LAKE_FINISH=8, ASPHALT_FINISH=9, WALKWAY_FINISH=10,
                     SHORE_FINISH=11, CURB_FINISH=12, ROAD_PAINT_FINISH=13, GRASS_BLADE=14, POOL_FINISH=15,
                     GATE_ROAD_FINISH=16, GATE_PAINT_FINISH=17, GATE_WALKWAY_FINISH=18, FACADE_GLASS=19, BARK_FINISH=20, PALM_BARK=21, INTERNAL_ASPHALT=22, LAMP_BANNER=23,
                     BRUSHED_BRONZE=24, POLISHED_GRANITE=25, CUT_STONE=26, CERAMIC_PANELS=27,
                     MINERAL_WALL=28, RED_BRICK=29, HARDWOOD=30, POOL_TILE=31,
                     FOUNTAIN_WATER=32, FOUNTAIN_JET=33, FOUNTAIN_DROP=34, LUMINAIRE=35,
                     ANODIZED_FRAME=36, PLAZA_PAVERS=37, BASIN_RIM=38, PANE_GLASS=39,
                     WINDOW_TILE=40, STREET_GLASS=41, STREET_BASE=42, STREET_LIGHT=43, STREET_SOIL=44, SHOP_DISPLAY=45, SHOP_SIGN=46, ARCADE_INTERIOR=47, SOUTH_PAVER=48,
                     LAKE_TOWER=49, LAKE_FIXTURE=50, LAKE_BULB=51, LAKE_LEAF=52, LAKE_WOOD=53, LAKE_GRASS=54, CITY_ENVELOPE=55, SOUTH_DETAIL=56, SOUTH_STUDENT=57 };
#include "scene/CampusStreets.h"
#include "scene/CampusModelLayers.h"
#include "scene/CampusAsset.h"
#include "scene/CampusGates.h"
#include "controls/CampusPlaces.h"

// 运行目录设为 exe 所在目录，使双击或从其他当前目录启动都能定位资源。
void enterExecutableDirectory() {
#ifdef _WIN32
    std::vector<wchar_t> path(32768);
    DWORD length = GetModuleFileNameW(NULL, &path[0], static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) throw std::runtime_error("Cannot locate executable directory");
    std::wstring value(&path[0], length);
    size_t last = value.find_last_of(L"\\/");
    if (last == std::wstring::npos || !SetCurrentDirectoryW(value.substr(0, last).c_str()))
        throw std::runtime_error("Cannot enter executable directory");
    SetConsoleOutputCP(CP_UTF8);
#endif
}

// 相机与输入
#include "controls/CampusCamera.h"
#include "controls/CampusMap.h"
#include "controls/CampusInput.h"

// 场景及其地表约束
#include "scene/CampusTerrain.h"
#include "scene/CampusMotion.h"
#include "scene/CampusPackages.h"
#include "scene/CampusSouthEvening.h"
#include "scene/CampusTrees.h"
#include "scene/CampusWenshan.h"
#include "render/CampusLighting.h"
#include "render/CampusSite.h"
#include "scene/WalkSurfaces.h"
#include "controls/AvatarController.h"
#include "checks/WalkChecks.h"

// 光照、材质与绘制通道
#include "render/CampusMaterials.h"
#include "render/CampusBuildings.h"
#include "render/CampusGroundJobs.h"
#include "render/CampusContact.h"
#include "render/CampusProbe.h"
#include "scene/CampusSouthStudents.h"
#include "render/CampusLampShadows.h"
#include "render/CampusRenderer.h"
#include "scene/CampusLandmarks.h"
#include "scene/CampusWorld.h"
#include "render/CampusPasses.h"

void saveScreenshot(const std::string& path, int width, int height) {
    std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 3);
    glPixelStorei(GL_PACK_ALIGNMENT,1); glReadBuffer(GL_BACK);
    glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,&pixels[0]);
    std::ofstream file(path.c_str(),std::ios::binary);
    if (!file) throw std::runtime_error("Cannot write screenshot: " + path);
    file << "P6\n" << width << " " << height << "\n255\n";
    for (int y=height-1;y>=0;--y)
        file.write(reinterpret_cast<const char*>(&pixels[static_cast<size_t>(y)*width*3]),width*3);
    if (!file) throw std::runtime_error("Cannot complete screenshot: " + path);
}

#include "checks/CampusLightChecks.h"
#include "checks/CampusStreetReview.h"
#include "checks/CampusWenshanChecks.h"
#include "checks/CampusSelfTest.h"
#include "checks/MotionChecks.h"
#include "checks/CampusFilm.h"
#include "checks/MotionReview.h"
#include "checks/ClockReview.h"
#include "checks/SouthReview.h"
#include "checks/MapGallery.h"
#include "checks/ZhiliChecks.h"
#include "checks/CampusCommands.h"
} // namespace

int main(int argc, char** argv) {
    GLFWwindow* window = NULL;
    // 诊断调用即使参数解析失败也向控制台报告，不让隐藏窗口等待对话框。
    bool silentErrors=false;
    for(int i=1;i<argc;++i)if(std::string(argv[i]).find("--capture=")==0)silentErrors=true;
    try {
        enterExecutableDirectory();
        checks::Options checkOptions;
        auto commands=checks::catalog(checkOptions);
        size_t selected=commands.size();
        if (argc==2 && std::string(argv[1])=="--list-checks") {
            for (const auto& item:commands) std::cout<<item.name<<"\n";
            return 0;
        }
        std::string capture;
        bool benchmark=false,noShadows=false,captureVisible=false,noLabels=false,hasCamera=false;
        bool cacheShadows=true,orbitBenchmark=true;
        glm::vec3 cameraEye,cameraTarget;
        std::string gatePreset;
        std::string corridorPreset;
        double captureDelay = 0.0;
        bool useContact=true;
        std::string reviewPrefix,streetReview,lakeReview,lakeMovie,motionReview,motionFilm,galleryFile,clockReview,clockFilm,southReview,southFilm;
        int viewPreset = 1,lightingMode=-1;
        float chooseHour=-1.f,chooseFov=0.f;
        bool autoCycle=false,clockPanel=false;
        int testWidth=0,testHeight=0;
        bool mapRequested=false,showHud=false;
        bool avatarMode=false,avatarCaptureWalk=false;
        for (int i=1;i<argc;++i) {
            const std::string arg(argv[i]);
            auto command=std::find_if(commands.begin(),commands.end(),
                [&](const checks::Command& c){ return arg==c.name; });
            if (command!=commands.end()) selected=std::min(selected,size_t(command-commands.begin()));
            else if (arg=="--map")mapRequested=true;
            else if (arg=="--hud")showHud=true;
            else if (arg.find("--gallery=")==0)galleryFile=arg.substr(10);
            else if (arg=="--no-composite")useContact=false;
            else if (arg.find("--wenshan-review=")==0)lakeReview=arg.substr(17);
            else if (arg.find("--wenshan-film=")==0)lakeMovie=arg.substr(15);
            else if (arg.find("--motion-review=")==0)motionReview=arg.substr(16);
            else if (arg.find("--motion-film=")==0)motionFilm=arg.substr(14);
            else if (arg.find("--gpu-review=")==0)reviewPrefix=arg.substr(13);
            else if (arg.find("--street-review=")==0)streetReview=arg.substr(16);
            else if (arg=="--light=day")lightingMode=0;
            else if (arg=="--light=dawn")lightingMode=3;
            else if (arg.find("--time=")==0)chooseHour=CampusClock::parse(arg.substr(7));
            else if (arg=="--cycle")autoCycle=true;
            else if (arg.find("--fov=")==0){
                std::istringstream v(arg.substr(6));
                if(!(v>>chooseFov)||!std::isfinite(chooseFov)||chooseFov<12.f||chooseFov>102.f||v.peek()!=EOF)
                    throw std::runtime_error("--fov expects vertical degrees from 12 to 102");
            }
            else if (arg.find("--clock-film=")==0)clockFilm=arg.substr(13);
            else if (arg.find("--south-review=")==0)southReview=arg.substr(15);
            else if (arg.find("--south-film=")==0)southFilm=arg.substr(13);
            else if (arg.find("--clock-review=")==0)clockReview=arg.substr(15);
            else if (arg=="--time-panel"){clockPanel=true;showHud=true;}
            else if (arg.find("--size=")==0) {
                std::istringstream value(arg.substr(7));char x=0;
                if(!(value>>testWidth>>x>>testHeight) || x!='x' || testWidth<800 || testWidth>4096 ||
                   testHeight<520 || testHeight>2400 || value.peek()!=EOF)
                    throw std::runtime_error("--size expects WIDTHxHEIGHT, width 800-4096 and height 520-2400");
            }
            else if (arg=="--light=sunset")lightingMode=1;
            else if (arg=="--light=night")lightingMode=2;
            else if (arg == "--avatar") avatarMode=true;
            else if (arg == "--avatar-capture-walk") { avatarMode=true; avatarCaptureWalk=true; }
            else if (arg == "--benchmark") benchmark = true;
            else if (arg == "--benchmark-static") { benchmark = true; orbitBenchmark = false; }
            else if (arg == "--no-shadows") noShadows = true;
            else if (arg == "--no-shadow-cache") cacheShadows = false;
            else if (arg == "--no-labels") noLabels = true;
            else if (arg == "--capture-visible") captureVisible = true;
            else if (arg == "--kaifeng-door-open") checkOptions.kaifengOpen = true;
            else if (arg.find("--camera=") == 0) {
                std::string values=arg.substr(9); std::replace(values.begin(),values.end(),',',' ');
                std::istringstream row(values); std::string extra;
                if (!(row>>cameraEye.x>>cameraEye.y>>cameraEye.z>>cameraTarget.x>>cameraTarget.y>>cameraTarget.z) || (row>>extra))
                    throw std::runtime_error("--camera expects eyeX,eyeY,eyeZ,targetX,targetY,targetZ");
                for (int k=0;k<3;++k) if (!std::isfinite(cameraEye[k]) || !std::isfinite(cameraTarget[k]))
                    throw std::runtime_error("Non-finite camera");
                if (glm::length(cameraTarget-cameraEye)<.01f) throw std::runtime_error("Empty camera direction");
                hasCamera=true;
            }
            else if (arg.find("--asset-angle=") == 0) {
                const std::string value=arg.substr(14); char* end=NULL;
                checkOptions.assetAngle=std::strtof(value.c_str(),&end);
                if (value.empty() || !end || *end || !std::isfinite(checkOptions.assetAngle))
                    throw std::runtime_error("Invalid --asset-angle: "+value);
                checkOptions.hasAssetAngle=true;
            }
            else if (arg.find("--capture=") == 0) capture = arg.substr(10);
            else if (arg.find("--capture-delay=") == 0) captureDelay = std::max(0.0, std::atof(arg.substr(16).c_str()));
            else if (arg.find("--view=") == 0) viewPreset = std::atoi(arg.substr(7).c_str());
            else if (arg.find("--gate=") == 0) gatePreset = arg.substr(7);
            else if (arg.find("--corridor=") == 0) corridorPreset = arg.substr(11);
            else throw std::runtime_error("Unknown argument: " + arg);
        }
        const bool lakeExport=!lakeReview.empty() || !lakeMovie.empty();
        const bool clockExport=!clockReview.empty() || !clockFilm.empty();
        const bool southExport=!southReview.empty() || !southFilm.empty();
        const bool motionExport=!motionReview.empty() || !motionFilm.empty() || clockExport || southExport;
        silentErrors=!galleryFile.empty() || motionExport || lakeExport || !capture.empty() || !reviewPrefix.empty() ||
                     !streetReview.empty() || benchmark || selected<commands.size();
        if (selected<commands.size()) return commands[selected].run();
        // OpenGL 上下文只在主线程使用。建立窗口时，CPU 已经开始解码和整理建筑。
        CampusBuildings buildings;
        GroundJobs ground;
        campus::LoadingQueue loading;
        traceLoad("queue");
        ground.schedule(loading);
        buildings.schedule(loading);
        loading.start(prefetchCampusResource);
        traceLoad("glfw");
        if (!glfwInit()) throw std::runtime_error("GLFW initialization failed");
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
        glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_SAMPLES,4);
        if (!galleryFile.empty() || motionExport || lakeExport || (!capture.empty() && !captureVisible) || !reviewPrefix.empty() || !streetReview.empty() || benchmark) glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
        int initialWidth=1280,initialHeight=800;
        if(southExport){initialWidth=1440;initialHeight=1080;}
        else if(lakeExport){initialWidth=lakeReview.empty()?1440:1702;initialHeight=lakeReview.empty()?1080:1276;}
        else if(isEveningView(viewPreset)){
            if(!capture.empty()&&!captureVisible){
                initialWidth=1702;initialHeight=1276;
            }else{
                // 以照片的 4:3 构图启动，保留用户自由缩放窗口的能力。
                int mx=0,my=0,mw=1280,mh=960;
                if(auto monitor=glfwGetPrimaryMonitor())glfwGetMonitorWorkarea(monitor,&mx,&my,&mw,&mh);
                int quarter=std::max(200,std::min(320,std::min((mw-56)/4,(mh-88)/3)));
                initialWidth=4*quarter;initialHeight=3*quarter;
            }
        }
        if(lightingMode<0)lightingMode=isEveningView(viewPreset)?2:0;
        traceLoad("window");
        if(testWidth && !motionExport && !lakeExport && !capture.empty()){
            initialWidth=testWidth;initialHeight=testHeight;
        }
        window = glfwCreateWindow(initialWidth,initialHeight,u8"深圳大学 · 粤海校园漫游",NULL,NULL);
        if (!window) throw std::runtime_error("OpenGL window creation failed");
        traceLoad("context");
        glfwMakeContextCurrent(window); glfwSwapInterval(benchmark ? 0 : 1);
        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
            throw std::runtime_error("GLAD initialization failed");
        std::cout << "OpenGL renderer: " << glGetString(GL_RENDERER) << "\n";
        printHelp();
        State state;
        state.clock.preset(lightingMode);
        if(chooseHour>=0.f)state.clock.set(chooseHour);
        state.clock.playing=autoCycle;
        state.contactShading=useContact;
        resetView(state,viewPreset); if (noShadows) state.shadows = false;
        if (checkOptions.kaifengOpen) { state.kaifengDoorOpen=true; state.kaifengDoor=1.0f; }
        if (noLabels) state.placeNames=false;
        if (!gatePreset.empty()) {
            const std::vector<GateView>& views=campusGateViews();
            size_t index=0;while (index<views.size() && views[index].id!=gatePreset) ++index;
            if (index==views.size()) throw std::runtime_error("Unknown campus gate: "+gatePreset);
            selectGateView(state,static_cast<int>(index));
        }
        if (!corridorPreset.empty()) {
            // 样板机位单独保存，保持校门巡览的顺序和数量。
            const std::vector<GateView> views=readGateViews("assets/campus-lide-corridor-views.tsv");
            auto preset=std::find_if(views.begin(),views.end(),[&](const GateView& view) {
                return view.id==corridorPreset;
            });
            if (preset==views.end()) throw std::runtime_error("Unknown Lide corridor view: "+corridorPreset);
            aimCamera(state,preset->eye,preset->target);
            state.speed=10;
        }
        if (hasCamera) { aimCamera(state,cameraEye,cameraTarget); state.groundFollow=false; }
        if(chooseFov>0)state.fov=chooseFov;
        if (avatarMode) {
            if (!hasCamera && gatePreset.empty() && corridorPreset.empty())
                beginAvatarVisit(state);
            state.avatar=true;
        }
        glfwSetWindowSizeLimits(window,800,520,GLFW_DONT_CARE,GLFW_DONT_CARE);
        glEnable(GL_DEPTH_TEST);glEnable(GL_MULTISAMPLE);
        {
            traceLoad("map");
            nav::Map map(state);
            map.attach(window);
            glfwSetWindowUserPointer(window,&map);
            glfwSetKeyCallback(window,keyCallback);
            glfwSetMouseButtonCallback(window,mouseButton);
            glfwSetCursorPosCallback(window,cursorPosition);
            glfwSetScrollCallback(window,scrollCallback);
            glfwSetWindowSizeCallback(window,[](GLFWwindow* w,int width,int height){navigation(w).resize(width,height);});
            glfwSetCharCallback(window,[](GLFWwindow* w,unsigned cp){navigation(w).character(cp);});
            glfwSetWindowFocusCallback(window,[](GLFWwindow* w,int focus){
                if(!focus){
                    auto& m=navigation(w);
                    m.down=m.drag=m.state.dragging=m.state.clock.dragging=false;
                    m.pressed=nav::Map::None;
                }
            });
            // 普通启动先显示导览；外部指定相机、测试和旧的截图流程仍可直达三维视角。
            map.open(!benchmark && (mapRequested || argc==1));
            map.hud.expanded=clockPanel&&!map.opened;
            double nextTick=0;
            std::string lastMapPaint;
            if(map.opened || glfwGetWindowAttrib(window,GLFW_VISIBLE)){
                campusLoadingTick=[&](){
                    const double now=glfwGetTime();
                    if(now<nextTick)return;
                    nextTick=now+.105;
                    glfwPollEvents();
                    int pw,ph;glfwGetFramebufferSize(window,&pw,&ph);
                    if(pw<=0 || ph<=0)return;
                    // 继续处理输入；只有可见状态发生变化时才重绘地图，不在传输中反复阻塞交换缓冲。
                    std::ostringstream stamp;
                    stamp<<pw<<' '<<ph<<' '<<map.opened<<' '<<map.reference<<' '<<map.category
                         <<' '<<map.current<<' '<<map.hover<<' '<<map.focus<<' '<<map.scroll
                         <<' '<<map.pan.x<<' '<<map.pan.y<<' '<<map.zoom<<' '<<map.typing
                         <<' '<<(map.typing?int(now*2):0)<<' '<<state.clock.mode<<' '<<map.query;
                    if (stamp.str()==lastMapPaint) return;
                    lastMapPaint=stamp.str();
                    // 渲染器尚在构造。还原上传程序使用的绑定，不把地图 VAO 或字体传给三维模型。
                    GLint active,texture,program,vao,buffer;
                    glGetIntegerv(GL_ACTIVE_TEXTURE,&active);glActiveTexture(GL_TEXTURE0);
                    glGetIntegerv(GL_TEXTURE_BINDING_2D,&texture);glGetIntegerv(GL_CURRENT_PROGRAM,&program);
                    glGetIntegerv(GL_VERTEX_ARRAY_BINDING,&vao);glGetIntegerv(GL_ARRAY_BUFFER_BINDING,&buffer);
                    glViewport(0,0,pw,ph);map.draw(pw,ph,true);glfwSwapBuffers(window);
                    glBindTexture(GL_TEXTURE_2D,texture);glActiveTexture(active);glUseProgram(program);
                    glBindVertexArray(vao);glBindBuffer(GL_ARRAY_BUFFER,buffer);
                };
                campusLoadingTick();
                std::cout<<"Campus map ready. Loading geometry.\n"<<std::flush;
            }
            traceLoad("map-drawn");
            loading.wait(campusLoadingTick);
            traceLoad("geometry");
            Renderer renderer(std::move(buildings),ground);
            ground=GroundJobs{};
            traceLoad("cleanup");
            loading.release();
            campusLoadingTick=nullptr;
            std::set<std::string> landmarks;
            for(const auto& entry:map.entries)landmarks.insert(entry.name);
            renderer.placeLabels.keepLandmarks(landmarks);
            if (renderer.buildings.lideAsset && renderer.buildings.lideAsset->hasInteraction()) {
                state.lideAvailable=true; state.lideMaxAngle=renderer.buildings.lideAsset->maximumAngle();
            }
            if (checkOptions.hasAssetAngle) {
                if (!renderer.buildings.lideAsset) throw std::runtime_error("--asset-angle requires the Lide asset package");
                renderer.buildings.lideAsset->validateAngle(checkOptions.assetAngle);
                state.lideAngle=checkOptions.assetAngle; state.lideLowered=std::abs(checkOptions.assetAngle)>1e-6f;
            }
            map.home=state;
            if (state.avatar) moveAvatar(state,renderer.heights,renderer.walking,0,false,false,false,false);
            if(!galleryFile.empty()){
                exportCampusGallery(renderer,galleryFile);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }
            if(southExport){
                reviewSouth(renderer,window,southReview,southFilm);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }else if(clockExport){
                reviewTimeline(renderer,window,clockReview,clockFilm);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }else if(motionExport){
                reviewMotion(renderer,window,motionReview,motionFilm,showHud);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }
            if(lakeExport){
                renderWenshanSequence(renderer,window,lakeReview,lakeMovie);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }
            if(!streetReview.empty()){
                reviewStreetViews(renderer,window,streetReview,!noShadows);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }
            if(!reviewPrefix.empty()){
                reviewCampusLight(renderer,window,reviewPrefix);
                glfwSetWindowShouldClose(window,GLFW_TRUE);
            }
            // 加载完成后刷新控制台，便于确认交互已经可用。
            traceLoad("ready");
            std::cout << "Campus scene ready.\n" << std::flush;
            double previous = glfwGetTime(), start = previous;
            int frames = 0;
            float waterClock=0.f;
            bool paused=map.opened;
            while (!glfwWindowShouldClose(window)) {
                double now = glfwGetTime();
                const float elapsed=paused?0.f:static_cast<float>(std::min(now-previous,.125));
                const float dt=std::min(elapsed,.05f);
                previous=now;
                paused=map.opened;
                if (!benchmark && !map.opened) {
                    waterClock+=dt;
                    state.clock.tick(elapsed);
                    if(map.hud.hidden)map.hud.hideAge+=elapsed;
                    updateObjects(state,dt,glfwGetKey(window,GLFW_KEY_LEFT)==GLFW_PRESS,glfwGetKey(window,GLFW_KEY_RIGHT)==GLFW_PRESS,
                                  glfwGetKey(window,GLFW_KEY_J)==GLFW_PRESS,glfwGetKey(window,GLFW_KEY_L)==GLFW_PRESS,
                                  renderer.shuttleRoute.length());
                    const bool fast=glfwGetKey(window,GLFW_KEY_LEFT_SHIFT)==GLFW_PRESS ||
                                    glfwGetKey(window,GLFW_KEY_RIGHT_SHIFT)==GLFW_PRESS;
                    float speed = dt * state.speed * (fast ? 2.5f : 1.0f);
                    const bool w=glfwGetKey(window,GLFW_KEY_W)==GLFW_PRESS;
                    const bool a=glfwGetKey(window,GLFW_KEY_A)==GLFW_PRESS;
                    const bool back=glfwGetKey(window,GLFW_KEY_S)==GLFW_PRESS;
                    const bool d=glfwGetKey(window,GLFW_KEY_D)==GLFW_PRESS;
                    if (state.avatar || state.groundFollow) {
                        moveAvatar(state,renderer.heights,renderer.walking,elapsed,
                                   w || (avatarCaptureWalk && !capture.empty()),a,back,d,fast);
                    } else {
                        moveCamera(state,speed,w,a,back,d,
                        glfwGetKey(window,GLFW_KEY_Q)==GLFW_PRESS,glfwGetKey(window,GLFW_KEY_E)==GLFW_PRESS);
                        state.position.x=glm::clamp(state.position.x,renderer.heights.x0+1,renderer.heights.x1-1);
                        state.position.z=glm::clamp(state.position.z,renderer.heights.z0+1,renderer.heights.z1-1);
                        float ground=renderer.heights.at(state.position.x,state.position.z);
                        state.position.y=std::max(state.position.y,ground+AvatarMotion::eyeHeight());
                    }
                    if (state.busFollow) {
                        ShuttlePose pose=renderer.shuttleRoute.pose(state.busDistance,renderer.heights);
                        glm::vec3 forward(pose.tangent.x,0,pose.tangent.y);
                        glm::vec3 eye=pose.position-forward*8.0f+glm::vec3(0,4.0f,0);
                        eye.y=std::max(eye.y,renderer.heights.at(eye.x,eye.z)+1.8f);
                        aimCamera(state,eye,pose.position+forward*2.0f+glm::vec3(0,1.2f,0));
                    }
                    if (state.swanFollow) {
                        SwanPose pose=renderer.swanRoute.pose(state.swanTime,0);
                        glm::vec3 forward(pose.tangent.x,0,pose.tangent.y), side(-forward.z,0,forward.x);
                        glm::vec3 eye=pose.position-forward*2.5f+side*6.0f+glm::vec3(0,2.2f,0);
                        eye.y=std::max(eye.y,renderer.heights.at(eye.x,eye.z)+1.8f);
                        aimCamera(state,eye,pose.position-forward*1.4f+glm::vec3(0,.4f,0));
                    }
                } else if (benchmark && orbitBenchmark) {
                    state.yaw += dt * 8.0f;
                }
                int width=0,height=0; glfwGetFramebufferSize(window,&width,&height);
                if (width > 0 && height > 0) {
                    if(!map.opened)render(renderer,state,width,height,waterClock,cacheShadows,!map.hud.hidden);
                    else {glBindFramebuffer(GL_FRAMEBUFFER,0);glViewport(0,0,width,height);}
                    if(!benchmark && (capture.empty() || mapRequested || showHud))map.draw(width,height);
                    if (!frames && std::getenv("CAMPUS_LOAD_TRACE")) {
                        glFinish();
                        traceLoad("frame");
                    }
                    if (!capture.empty() && now - start >= captureDelay) {
                        saveScreenshot(capture,width,height);
                        std::cout << "Map open=" << map.opened << " reference=" << map.reference << " zoom=" << map.zoom << " speed=" << state.speed << " entries=" << map.entries.size() << " pins=" << map.pins.size() << " dialZoom=" <<map.compass.zoom << " dialHeading=" << map.compass.view(state).angle << "\n";
                        std::cout<<"Light mode="<<state.clock.mode<<" wide="<<renderer.wideLighting
                                 <<" hour="<<state.clock.hour<<" playing="<<state.clock.playing
                                 <<" rate="<<state.clock.speed<<" clockPanel="<<map.hud.expanded<<" hidden="<<map.hud.hidden<<"\n";
                        std::cout << "Capture state: yaw=" << state.yaw << " pitch=" << state.pitch
                                  << " position=" << state.position.x << "," << state.position.y << "," << state.position.z
                                  << " sculpture=" << state.armillaryAngle << " busDistance=" << state.busDistance
                                  << " swanTime=" << state.swanTime << " swansActive=" << state.swansActive << " swanFollow=" << state.swanFollow
                                  << " kaifengDoor=" << state.kaifengDoor
                                  << " placeNames=" << state.placeNames << " visibleLabels=" << renderer.placeLabels.visibleCount
                                  << " gateSelection=" << state.gateSelection
                                  << " groundFollow=" << state.groundFollow
                                  << " avatar=" << state.avatar << " avatarYaw=" << state.avatarYaw << " avatarDistance=" << state.avatarDistance
                                  << " gaitPhase=" << state.gaitPhase << " walkBlend=" << state.walkBlend
                                  << " runBlend=" << state.motion.runBlend << " travelSpeed=" << glm::length(state.motion.velocity)
                                  << " airborne=" << state.motion.airborne << " jumps=" << state.motion.jumpCount
                                  << " support=" << state.motion.support << " peakLift=" << state.motion.peakLift
                                  << " shadowCacheReuses=" << renderer.staticShadowReuses
                                  << " shadows=" << state.shadows << "\n";
                        break;
                    }
                    if (benchmark) glFinish();
                    glfwSwapBuffers(window); ++frames;
                }
                if(map.opened && capture.empty() && !renderer.textures.warm() && !renderer.buildingTextures.warm())glfwWaitEventsTimeout(map.typing?.08:.20);
                else glfwPollEvents();
                if (benchmark && frames >= 240) {
                    double elapsed = glfwGetTime()-start;
                    std::cout << "Static shadow cache reuses: " << renderer.staticShadowReuses << '\n';
                    std::cout << "Benchmark: " << frames << " frames / " << elapsed << " s = " << frames/elapsed
                              << " FPS at " << width << "x" << height << " (hidden window, vsync off).\n";
                    break;
                }
            }
        }
        glfwDestroyWindow(window); glfwTerminate();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
#ifdef _WIN32
        if (!silentErrors) MessageBoxA(NULL,e.what(),"Campus scene error",MB_OK | MB_ICONERROR);
#endif
        if (window) glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
}
