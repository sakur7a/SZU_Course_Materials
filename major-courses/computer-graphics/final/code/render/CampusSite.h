#pragma once
// 优先使用最近一次已接入的局部修正层。表的顺序保留老版本缺少新楼时的回退行为。
struct CampusLayer {
    bool (*installed)();
    const char* root;
};
std::string chooseLayer(const char* filename,std::initializer_list<CampusLayer> layers) {
    for (const auto& layer:layers)
        if (layer.installed()) return std::string(layer.root)+filename;
    return std::string("assets/")+filename;
}

std::string terrainLayer() {
    return chooseLayer("campus-terrain.mesh",{
        {southCampusInstalled,southCampusRuntime}, {wuyuzhangInstalled,wuyuzhangRuntime},
        {huiyiInstalled,huiyiRuntime}, {huicuiInstalled,huicuiRuntime}, {huideInstalled,huideRuntime},
        {zhirouInstalled,zhirouRuntime}, {beixiaInstalled,beixiaRuntime}, {alumniInstalled,alumniRuntime},
        {xiyuanInstalled,xiyuanRuntime}, {nanqiuInstalled,nanqiuRuntime}, {huiyunInstalled,huiyunRuntime},
        {huizhiInstalled,huizhiRuntime}, {huiziInstalled,huiziRuntime}, {huiyuanInstalled,huiyuanRuntime},
        {huizhenInstalled,huizhenRuntime}, {huiguangInstalled,huiguangRuntime},
        {internationalInstalled,internationalRuntime}, {milanInstalled,milanRuntime},
        {lingxiaoInstalled,lingxiaoRuntime}, {benyuanInstalled,benyuanRuntime},
        {eastDormsInstalled,eastDormRuntime}, {eastCanteensInstalled,eastCanteenRuntime},
        {litianInstalled,litianRuntime}
    });
}

// 路面与人物用同一份接坡结果。C++11 的局部静态初始化保证多个工作线程只计算一次。
const std::vector<Vertex>& currentSidewalk() {
    static const auto mesh=fitRoadMesh(chooseLayer("campus-network-sidewalk.mesh",{
        {roadDetailInstalled,roadDetailRuntime}, {southCampusInstalled,southCampusRuntime},
        {wuyuzhangInstalled,wuyuzhangRuntime}, {huiyiInstalled,huiyiRuntime},
        {huiwenInstalled,huiwenRuntime}, {zhirouInstalled,zhirouRuntime}, {huiguangInstalled,huiguangRuntime},
        {milanInstalled,milanRuntime}, {lingxiaoInstalled,lingxiaoRuntime}, {benyuanInstalled,benyuanRuntime}
    }),"sidewalk");
    return mesh;
}

const std::vector<Vertex>& currentFootpaths() {
    static const auto mesh=landscapePaths(chooseLayer("campus-network-paths.mesh",{
        {roadDetailInstalled,roadDetailRuntime}, {southCampusInstalled,southCampusRuntime},
        {huiyiInstalled,huiyiRuntime}, {huiwenInstalled,huiwenRuntime},
        {qiaoyuanTwoInstalled,qiaoyuanTwoRuntime}, {qiaoyuanOneInstalled,qiaoyuanOneRuntime},
        {stonePlazaInstalled,stonePlazaRuntime}, {huiyunInstalled,huiyunRuntime},
        {huizhiInstalled,huizhiRuntime}, {huiziInstalled,huiziRuntime},
        {internationalInstalled,internationalRuntime}
    }));
    return mesh;
}
