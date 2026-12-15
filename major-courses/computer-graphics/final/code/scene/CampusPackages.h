#pragma once
// 独立建筑包的依赖校验与旧版网格回退。
const char* litianRuntime = "assets/modeling/litian-canteen/";
const char* eastCanteenRuntime = "assets/modeling/east-canteens/";
const char* eastDormRuntime = "assets/modeling/east-dorms/";
const char* newZhaiRuntime = "assets/modeling/new-zhai/";
const char* benyuanRuntime = "assets/modeling/benyuan-building/";
const char* lingxiaoRuntime = "assets/modeling/lingxiao-dormitory/";
const char* milanRuntime = "assets/modeling/milan-dormitory/";
const char* internationalRuntime = "assets/modeling/international-dormitory/";
const char* internationalCanopyMaterial = "international_rooflight";
const char* huiguangRuntime = "assets/modeling/huiguang-building/";
const char* huizhenRuntime = "assets/modeling/huizhen-building/";
const char* huiyuanRuntime = "assets/modeling/huiyuan-building/";
const char* huidianRuntime = "assets/modeling/huidian-library/";
const char* huiziRuntime = "assets/modeling/huizi-building/";
const char* huizhiRuntime = "assets/modeling/huizhi-library/";
const char* huizhiGuardMaterial = "tinted_balustrade";
const char* huiyunRuntime = "assets/modeling/huiyun-building/";
const char* huiyunCanopyMaterial = "canopy";
const char* stonePlazaRuntime = "assets/modeling/stone-plaza/";
const char* nanqiuRuntime = "assets/modeling/nanqiu-pool/";
const char* taoliRuntime = "assets/modeling/taoli-dormitory/";
const char* huixingRuntime = "assets/modeling/huixing-building/";
const char* yanhuiRuntime = "assets/modeling/yanhui-center/";
const char* kaifengRuntime = "assets/modeling/kaifeng-canteen/";
const char* qiaoyuanOneRuntime = "assets/modeling/qiaoyuan-phase-one/";
const char* qiaoyuanTwoRuntime = "assets/modeling/qiaoyuan-phase-two/";
const char* xiyuanRuntime = "assets/modeling/xiyuan-galleries/";
const char* alumniRuntime = "assets/modeling/alumni-square/";
const char* yuanpingRuntime = "assets/modeling/yuanping-gymnasium/";
const char* beixiaRuntime = "assets/modeling/beixia-pool/";
const char* zhirouRuntime = "assets/modeling/zhirou-gymnasium/";
const char* huiyanRuntime = "assets/modeling/huiyan-building/";
const char* golfRuntime = "assets/modeling/golf-practice-pavilion/";
const char* stadiumRuntime = "assets/modeling/yuehai-stadium/";
const char* archiveRuntime = "assets/modeling/archive-building/";
const char* huiwenRuntime = "assets/modeling/huiwen-complex/";
const char* huideRuntime = "assets/modeling/huide-complex/";
const char* huiyuRuntime = "assets/modeling/huiyu-building/";
const char* huicuiRuntime = "assets/modeling/huicui-building/";
const char* huiyiRuntime = "assets/modeling/huiyi-complex/";
const char* wuyuzhangRuntime = "assets/modeling/wuyuzhang-building/";
const char* southCampusRuntime = "assets/modeling/south-campus/";
const char* roadDetailRuntime = "assets/modeling/road-detail/";
const char* curbDetailRuntime = "assets/modeling/curb-detail/";
const char* zhichengRoadRuntime = "assets/modeling/zhicheng-road-approach/";
const char* southCampusIds[] = {
    "south-canteen","zhiyi-building","zhizhen-studio-complex","zhili-complex",
    "zhizhi-l4-complex","zhigong-building","zhixin-building","zhiteng-building","zhiyuan-building"
};
const char* stonePlazaCanopyMaterial = "shade";
constexpr std::array<const char*,3> newZhaiIds={{"juhan-dormitory","ziwei-dormitory","hongdou-dormitory"}};

bool litianInstalled() {
    static const bool installed = campus::exists(std::string(litianRuntime)+"placement.tsv");
    return installed;
}

bool eastCanteensInstalled() {
    static const bool installed = campus::exists(std::string(eastCanteenRuntime)+"installation.json");
    if (installed && !litianInstalled())
        throw std::runtime_error("The east canteen package requires the installed Litian asset");
    return installed;
}

const char* litianSceneRoot() {
    return litianInstalled() ? litianRuntime : "assets/";
}

const char* eastCanteenSceneRoot() {
    return eastCanteensInstalled() ? eastCanteenRuntime : litianSceneRoot();
}

bool eastDormsInstalled() {
    static const bool installed = campus::exists(std::string(eastDormRuntime)+"installation.json");
    if (installed && !eastCanteensInstalled())
        throw std::runtime_error("The east dorm package requires the installed east canteens");
    return installed;
}

const char* eastDormSceneRoot() {
    return eastDormsInstalled() ? eastDormRuntime : eastCanteenSceneRoot();
}

bool newZhaiInstalled() {
    static const bool installed = campus::exists(std::string(newZhaiRuntime)+"installation.json");
    if (installed && !eastDormsInstalled())
        throw std::runtime_error("The new Zhai package requires the installed east dorms");
    return installed;
}

bool benyuanInstalled() {
    static const bool installed = campus::exists(std::string(benyuanRuntime)+"installation.json");
    if (installed && !newZhaiInstalled())
        throw std::runtime_error("The Benyuan package requires the installed new Zhai assets");
    return installed;
}

bool lingxiaoInstalled() {
    static const bool installed = campus::exists(std::string(lingxiaoRuntime)+"installation.json");
    if (installed && !benyuanInstalled())
        throw std::runtime_error("The Lingxiao package requires the installed Benyuan scene");
    return installed;
}

const char* lingxiaoSceneRoot(const char* previous) {
    return lingxiaoInstalled() ? lingxiaoRuntime : previous;
}

bool milanInstalled() {
    static const bool installed = campus::exists(std::string(milanRuntime)+"installation.json");
    if (installed && !lingxiaoInstalled())
        throw std::runtime_error("The Milan package requires the installed Lingxiao scene");
    return installed;
}

std::string milanMesh(const char* previous,const char* name) {
    return std::string(milanInstalled() ? milanRuntime : lingxiaoSceneRoot(previous))+name;
}

bool internationalInstalled() {
    static const bool installed = campus::exists(std::string(internationalRuntime)+"installation.json");
    if (installed && !milanInstalled())
        throw std::runtime_error("The international dormitory package requires the installed Milan scene");
    return installed;
}

std::string internationalMesh(const char* previous,const char* name) {
    return internationalInstalled() ? std::string(internationalRuntime)+name : milanMesh(previous,name);
}

bool huiguangInstalled() {
    static const bool installed = campus::exists(std::string(huiguangRuntime)+"installation.json");
    if (installed && !internationalInstalled())
        throw std::runtime_error("The Huiguang package requires the installed International Dormitory scene");
    return installed;
}

std::string huiguangMesh(const std::string& previous,const char* name) {
    return huiguangInstalled() ? std::string(huiguangRuntime)+name : previous;
}

bool huizhenInstalled() {
    static const bool installed = campus::exists(std::string(huizhenRuntime)+"installation.json");
    if (installed && !huiguangInstalled())
        throw std::runtime_error("The Huizhen package requires the installed Huiguang scene");
    return installed;
}

std::string huizhenMesh(const std::string& previous,const char* name) {
    if (huizhenInstalled()) return std::string(huizhenRuntime)+name;
    return huiguangMesh(previous,name);
}

bool huiyuanInstalled() {
    static const bool installed = campus::exists(std::string(huiyuanRuntime)+"installation.json");
    if (installed && !huizhenInstalled())
        throw std::runtime_error("The Huiyuan package requires the installed Huizhen scene");
    return installed;
}

std::string huiyuanMesh(const char* name,const std::string& previous=std::string()) {
    if (huiyuanInstalled()) return std::string(huiyuanRuntime)+name;
    return previous.empty() ? std::string("assets/")+name : previous;
}

bool huidianInstalled() {
    static const bool installed = campus::exists(std::string(huidianRuntime)+"installation.json");
    if (installed && !huiyuanInstalled())
        throw std::runtime_error("The Huidian package requires the installed Huiyuan bridges");
    return installed;
}

bool huiziInstalled() {
    static const bool installed = campus::exists(std::string(huiziRuntime)+"installation.json");
    if (installed && !huidianInstalled())
        throw std::runtime_error("The Huizi package requires the installed Huidian bridge landings");
    return installed;
}

std::string huiziMesh(const char* name,const std::string& previous) {
    return huiziInstalled() ? std::string(huiziRuntime)+name : previous;
}

bool huizhiInstalled() {
    static const bool installed = campus::exists(std::string(huizhiRuntime)+"installation.json");
    if (installed && !huiziInstalled())
        throw std::runtime_error("The Huizhi package requires the installed Huizi campus surface");
    return installed;
}

std::string huizhiMesh(const char* name,const std::string& previous) {
    return huizhiInstalled() ? std::string(huizhiRuntime)+name : previous;
}

bool huiyunInstalled() {
    static const bool installed = campus::exists(std::string(huiyunRuntime)+"installation.json");
    if (installed && !huizhiInstalled())
        throw std::runtime_error("The Huiyun package requires the installed Huizhi campus surface");
    return installed;
}

std::string huiyunMesh(const char* name,const std::string& previous) {
    return huiyunInstalled() ? std::string(huiyunRuntime)+name : previous;
}

bool stonePlazaInstalled() {
    static const bool installed = campus::exists(std::string(stonePlazaRuntime)+"installation.json");
    if (installed && !huiyunInstalled())
        throw std::runtime_error("The Stone Plaza package requires the installed Huiyun scene");
    return installed;
}

std::string stonePlazaMesh(const char* name,const std::string& previous) {
    return stonePlazaInstalled() ? std::string(stonePlazaRuntime)+name : previous;
}

bool nanqiuInstalled() {
    static const bool installed=campus::exists(std::string(nanqiuRuntime)+"installation.json");
    if (installed && !stonePlazaInstalled())
        throw std::runtime_error("The Nanqiu package requires the installed Stone Plaza scene");
    return installed;
}

std::string nanqiuMesh(const char* name,const std::string& previous) {
    return nanqiuInstalled() ? std::string(nanqiuRuntime)+name : stonePlazaMesh(name,previous);
}

bool taoliInstalled() {
    static const bool installed=campus::exists(std::string(taoliRuntime)+"installation.json");
    if (installed && !nanqiuInstalled())
        throw std::runtime_error("The Taoli package requires the installed Nanqiu scene");
    return installed;
}

std::string taoliMesh(const char* name,const std::string& previous) {
    return taoliInstalled() ? std::string(taoliRuntime)+name : previous;
}

bool huixingInstalled() {
    static const bool installed=campus::exists(std::string(huixingRuntime)+"installation.json");
    return installed;
}

bool yanhuiInstalled() {
    static const bool installed=campus::exists(std::string(yanhuiRuntime)+"installation.json");
    return installed;
}

bool kaifengInstalled() {
    static const bool installed=campus::exists(std::string(kaifengRuntime)+"installation.json");
    return installed;
}

bool qiaoyuanOneInstalled() {
    static const bool installed=campus::exists(std::string(qiaoyuanOneRuntime)+"installation.json");
    if (installed && !stonePlazaInstalled())
        throw std::runtime_error("The phase-one courtyard requires the installed path baseline");
    return installed;
}

bool qiaoyuanTwoInstalled() {
    static const bool installed=campus::exists(std::string(qiaoyuanTwoRuntime)+"installation.json");
    if (installed && !qiaoyuanOneInstalled())
        throw std::runtime_error("The phase-two courtyard requires the installed phase-one path baseline");
    return installed;
}

bool xiyuanInstalled() {
    static const bool installed=campus::exists(std::string(xiyuanRuntime)+"installation.json");
    if (installed && !taoliInstalled())
        throw std::runtime_error("The Xiyuan package requires the installed Taoli and Nanqiu baselines");
    return installed;
}

std::string xiyuanMesh(const char* name,const std::string& previous) {
    return xiyuanInstalled() ? std::string(xiyuanRuntime)+name : previous;
}

bool alumniInstalled() {
    static const bool installed=campus::exists(std::string(alumniRuntime)+"installation.json");
    if (installed && !xiyuanInstalled())
        throw std::runtime_error("The Alumni Square package requires the installed Xiyuan scene baseline");
    return installed;
}

std::string alumniMesh(const char* name,const std::string& previous) {
    return alumniInstalled() ? std::string(alumniRuntime)+name : previous;
}

bool yuanpingInstalled() {
    static const bool installed=campus::exists(std::string(yuanpingRuntime)+"installation.json");
    return installed;
}

bool beixiaInstalled() {
    static const bool installed=campus::exists(std::string(beixiaRuntime)+"installation.json");
    if (installed && !alumniInstalled())
        throw std::runtime_error("The Beixia package requires the Alumni Square terrain baseline");
    return installed;
}

bool zhirouInstalled() {
    static const bool installed=campus::exists(std::string(zhirouRuntime)+"installation.json");
    if (installed && (!beixiaInstalled() || !huizhenInstalled()))
        throw std::runtime_error("The Zhirou package requires the active Beixia terrain and Huizhen facade baseline");
    return installed;
}

std::string zhirouMesh(const char* name,const std::string& previous) {
    return zhirouInstalled() ? std::string(zhirouRuntime)+name : previous;
}

bool huiyanInstalled() {
    static const bool installed=campus::exists(std::string(huiyanRuntime)+"installation.json");
    if (installed && !zhirouInstalled())
        throw std::runtime_error("The Huiyan package requires the active Zhirou roof and campus sidewalk baseline");
    return installed;
}

std::string huiyanMesh(const char* name,const std::string& previous) {
    return huiyanInstalled() ? std::string(huiyanRuntime)+name : previous;
}

bool stadiumInstalled() {
    static const bool installed=campus::exists(std::string(stadiumRuntime)+"installation.json");
    if (installed && !zhirouInstalled())
        throw std::runtime_error("The stadium package requires the active Zhirou terrain baseline");
    return installed;
}

bool archiveInstalled() {
    static const bool installed=campus::exists(std::string(archiveRuntime)+"installation.json");
    if (installed && !huiyanInstalled())
        throw std::runtime_error("The archive package requires the active Huiyan roof and campus sidewalk baseline");
    return installed;
}

std::string archiveRoofs(const std::string& previous) {
    return archiveInstalled() ? std::string(archiveRuntime)+"campus-roofs.mesh" : previous;
}

bool huiwenInstalled() {
    static const bool installed=campus::exists(std::string(huiwenRuntime)+"installation.json");
    if (installed && (!archiveInstalled() || !qiaoyuanTwoInstalled()))
        throw std::runtime_error("The Huiwen package requires the active campus roof and pedestrian mesh baselines");
    return installed;
}

std::string huiwenMesh(const char* name,const std::string& previous) {
    return huiwenInstalled() ? std::string(huiwenRuntime)+name : previous;
}

bool huideInstalled() {
    static const bool installed=campus::exists(std::string(huideRuntime)+"installation.json");
    if (installed && !huiwenInstalled())
        throw std::runtime_error("The Huide package requires the active Huiwen campus roof and sidewalk baseline");
    return installed;
}

std::string huideMesh(const char* name,const std::string& previous) {
    return huideInstalled() ? std::string(huideRuntime)+name : previous;
}

bool huiyuInstalled() {
    static const bool installed=campus::exists(std::string(huiyuRuntime)+"installation.json");
    if (installed && !huideInstalled())
        throw std::runtime_error("The Huiyu package requires the active Huide terrain and roof baseline");
    return installed;
}

std::string huiyuMesh(const char* name,const std::string& previous) {
    return huiyuInstalled() ? std::string(huiyuRuntime)+name : previous;
}

bool huicuiInstalled() {
    static const bool installed=campus::exists(std::string(huicuiRuntime)+"installation.json");
    if (installed && !huiyuInstalled())
        throw std::runtime_error("The Huicui package requires the active Huiyu shared architecture baseline");
    return installed;
}

std::string huicuiMesh(const char* name,const std::string& previous) {
    return huicuiInstalled() ? std::string(huicuiRuntime)+name : previous;
}

bool huiyiInstalled() {
    static const bool installed=campus::exists(std::string(huiyiRuntime)+"installation.json");
    if (installed && !huicuiInstalled())
        throw std::runtime_error("The Huiyi package requires the active Huicui terrain and shared architecture");
    return installed;
}

std::string huiyiMesh(const char* name,const std::string& previous) {
    return huiyiInstalled() ? std::string(huiyiRuntime)+name : previous;
}

bool wuyuzhangInstalled() {
    static const bool installed=campus::exists(std::string(wuyuzhangRuntime)+"installation.json");
    if (installed && !huiyiInstalled())
        throw std::runtime_error("The Wu Yuzhang package requires the active Huiyi campus baseline");
    return installed;
}

std::string wuyuzhangMesh(const char* name,const std::string& previous) {
    return wuyuzhangInstalled() ? std::string(wuyuzhangRuntime)+name : previous;
}

bool southCampusInstalled() {
    static const bool installed=campus::exists(std::string(southCampusRuntime)+"installation.json");
    if (installed && !wuyuzhangInstalled())
        throw std::runtime_error("The south campus requires the current Wu Yuzhang campus baseline");
    return installed;
}

std::string southCampusMesh(const char* name,const std::string& previous) {
    return southCampusInstalled() ? std::string(southCampusRuntime)+name : previous;
}

std::string southCampusShrubs(const std::string& previous) {
    const std::string fitted=std::string(southCampusRuntime)+"campus-network-shrubs.mesh";
    return southCampusInstalled() && campus::exists(fitted) ? fitted : previous;
}

bool roadDetailInstalled() {
    static const bool installed=campus::exists(std::string(roadDetailRuntime)+"installation.json");
    if (installed && !southCampusInstalled())
        throw std::runtime_error("The road detail package requires the south-campus baseline");
    return installed;
}

std::string roadDetailMesh(const char* name,const std::string& previous) {
    return roadDetailInstalled() ? std::string(roadDetailRuntime)+name : previous;
}

bool zhichengRoadInstalled() {
    static const bool installed=campus::exists(std::string(zhichengRoadRuntime)+"installation.json");
    if (installed && !roadDetailInstalled())
        throw std::runtime_error("The Zhicheng road approach requires the current campus road detail package");
    return installed;
}

std::string curbDetailMesh(const char* name,const char* previous) {
    static const bool installed=campus::exists(std::string(curbDetailRuntime)+"installation.json");
    return installed ? std::string(curbDetailRuntime)+name : previous;
}

bool golfInstalled() {
    static const bool installed=campus::exists(std::string(golfRuntime)+"installation.json");
    if (installed && !zhirouInstalled())
        throw std::runtime_error("The golf pavilion requires the active Zhirou terrain and campus sidewalk baseline");
    return installed;
}

std::unique_ptr<CampusAsset> loadInstalledCampusAsset(bool enabled,const char* root,const char* assetId) {
    if (!enabled) return nullptr;
    auto asset = CampusAsset::loadOptional(std::string(root)+assetId);
    if (!asset) throw std::runtime_error(std::string("Missing installed campus asset: ")+assetId);
    return asset;
}

std::unique_ptr<CampusAsset> loadKaifengAsset() {
    auto asset=loadInstalledCampusAsset(kaifengInstalled(),kaifengRuntime,"kaifeng-canteen");
    if (asset) asset->bindOpposedHinge("right_entry_hinge");
    return asset;
}

// 只影响预读。未选入的资源仍可通过同一目录按需读取。
// 根目录有建模历史留下的地形和宿舍外壳，优先预取分区细化层。
bool prefetchCampusResource(const std::string& name,size_t bytes) {
    if (name.find("avatar/")==0 || name=="navigation/guide-2023.ppm" ||
        name.find("/legacy/meshes/")!=std::string::npos) return false;
    if (name.size()>=5 && name.compare(name.size()-5,5,".mesh")==0)
        return name.find("modeling/")==0 || (bytes<=4*1024*1024 && name.find("campus-qiaoyuan-")!=0);
    if (name.size()>=4 && name.compare(name.size()-4,4,".ppm")==0)
        return name.find("campus-curb-distance.ppm")==std::string::npos;
    return name.size()>=5 && name.compare(name.size()-5,5,".rgba")==0;
}
