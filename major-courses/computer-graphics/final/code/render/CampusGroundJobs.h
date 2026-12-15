#pragma once
// CPU 先生成地表和步行查询索引，再创建使用这些数据的 GPU 对象。
// 人物和渲染器没有各自独立的道路版本。所有任务都在相机第一次移动前完成。
struct GroundJobs {
    std::unique_ptr<TerrainHeights> heights;
    std::unique_ptr<WalkSurfaces> walking;
    std::unique_ptr<streets::Layout> streets;
    std::unique_ptr<campus::PreparedMesh> terrain,road,curbs,verges,grass;
    std::vector<Vertex> shrubs,blades;

    void schedule(campus::LoadingQueue& queue) {
        queue.add([this]{
            heights.reset(new TerrainHeights);
            terrain.reset(new campus::PreparedMesh(landscapeTerrain(terrainLayer(),*heights)));
        });
        queue.add([]{ currentFootpaths(); });
        queue.add([]{ currentSidewalk(); });
        queue.add([this]{ walking.reset(new WalkSurfaces); });
        queue.add([this]{ streets.reset(new streets::Layout); });
        queue.add([this]{
            const std::string file=curbDetailMesh("campus-road-curbs.mesh","assets/campus-road-curbs.mesh");
            curbs.reset(new campus::PreparedMesh(fitRoadMesh(file,"curbs")));
        });
        queue.add([this]{ road.reset(new campus::PreparedMesh(fitRoadMesh("assets/campus-road-surface.mesh","surface"))); });
        queue.add([this]{ verges.reset(new campus::PreparedMesh(fitRoadMesh("assets/campus-network-verges.mesh","verges"))); });
        queue.add([this]{ grass.reset(new campus::PreparedMesh(fitRoadMesh("assets/campus-network-verge-grass.mesh","grass",false))); });
        queue.add([this]{
            auto file=chooseLayer("campus-network-shrubs.mesh",{
                {huiyuInstalled,huiyuRuntime},{zhirouInstalled,zhirouRuntime},
                {lingxiaoInstalled,lingxiaoRuntime},{eastDormsInstalled,eastDormRuntime},
                {litianInstalled,litianRuntime}
            });
            shrubs=grove::shrubs(fitRoadFixtures(southCampusShrubs(file),18));
        });
        queue.add([this]{ blades=makeLawnBlades(readMesh("assets/campus-lide-corridor-lawn.mesh")); });
    }
};
