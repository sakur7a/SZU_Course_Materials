#pragma once
// 全校树位与广场补植。
// 让人物碰撞、树冠和地面树荫使用同一份发布树位。
const glm::vec2 plazaPalms[]={{-101.8f,43.5f},{-101,46.8f},{-102.6f,47.2f},{-87.5f,37.6f},{-90,39},{-87,41}};

const std::vector<glm::vec4>& campusTreePositions() {
    static const std::vector<glm::vec4> positions=[]() {
        std::vector<glm::vec4> treePositions;
        // 两级树木网格共用一个实例列表。
        campus::Input trees(southCampusMesh("campus-trees.bin",wuyuzhangMesh("campus-trees.bin",huizhenMesh(std::string(benyuanInstalled() ? benyuanRuntime :
                                       (newZhaiInstalled() ? newZhaiRuntime : "assets/"))+"campus-trees.bin","campus-trees.bin"))),
                            std::ios::binary);
        std::uint32_t count = 0; trees.read(reinterpret_cast<char*>(&count),4);
        if (!trees || !count || count > 10000) throw std::runtime_error("Invalid campus tree instances");
        treePositions.resize(count);
        static_assert(sizeof(glm::vec4)==4*sizeof(float), "Unexpected instance layout");
        trees.read(reinterpret_cast<char*>(&treePositions[0]),static_cast<std::streamsize>(treePositions.size()*sizeof(glm::vec4)));
        if (!trees) throw std::runtime_error("Truncated campus tree instances");
        // 可靠标注的树点复用既有实例网格；零个点是有效的，不能把示意点当作实测。
        campus::Input annotated("assets/campus-annotated-trees.bin",std::ios::binary);
        std::uint32_t extra=0; annotated.read(reinterpret_cast<char*>(&extra),4);
        if (!annotated || extra>10000 || count+extra>10000) throw std::runtime_error("Invalid annotated tree instances");
        if (extra) {
            treePositions.resize(count+extra);
            annotated.read(reinterpret_cast<char*>(&treePositions[count]),static_cast<std::streamsize>(extra*sizeof(glm::vec4)));
            if (!annotated) throw std::runtime_error("Truncated annotated tree instances");
        }
        for (auto& tree:treePositions) tree.y+=roadGradeDelta(tree.x,tree.z);
        // 门前转角与 L2 楼梯的原大树遮挡柱廊，改用和建筑间距相符的树位。
        treePositions.erase(std::remove_if(treePositions.begin(),treePositions.end(),[](const glm::vec4& p){
            return (std::abs(p.x-282.24f)<.39f && std::abs(p.z-439.94f)<1.26f) ||
                   (std::abs(p.x-170.58f)<.31f && std::abs(p.z-418.08f)<.31f);
        }),treePositions.end());
        const auto& screen=zhili::sites().trees;
        treePositions.insert(treePositions.end(),screen.begin(),screen.end());
        // 文山湖两岸的十株补植同样参与遮阴、视锥裁剪与人物碰撞。
        const TerrainHeights terrain;
        const glm::vec2 grovePoints[]={{-397,177},{-391,181},{-381,171},{-363,178},{-403,190},
                                      {-221,207},{-216,215},{-219,222},{-212,202},{-215,195}};
        for (int i=0;i<10;++i) {
            const glm::vec2 p=grovePoints[i];
            treePositions.emplace_back(p.x,terrain.at(p.x,p.y),p.y,.68f*(1.53f+.26f*((i*7)%5)));
        }
        for (const auto& p:treePositions) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                std::abs(p.x)>1000 || std::abs(p.z)>1000 || !(p.w>0.f && p.w<5.f))
                throw std::runtime_error("Invalid campus tree transform");
        }
        return treePositions;
    }();
    return positions;
}
