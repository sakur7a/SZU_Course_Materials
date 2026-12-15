#pragma once
enum Texture { WHITE, CONCRETE, STONE, PAVING, GRASS, GLASS, WATER, HUIDIAN, HUIZHI,
    TREE_BARK, TREE_LEAVES, PALM_ATLAS, TREE_CANOPY, TREE_CLUSTER, CAMPUS_GROUND, FACADE_CREAM, FACADE_RED, FACADE_CITY,
    FACADE_STRIP, FACADE_PERFORATED, FACADE_TENG, FACADE_ATRIUM, ARCHIVE_SEAL,
    BASKETBALL_COURT, TENNIS_COURT, SUNDIAL_FACE, SUNDIAL_STONE, FACADE_QIAOMU, FACADE_QIAOSEN, FACADE_ZHAI,
    FACADE_GATE, GATE_SIGN, GATE_ADDRESS, SPORTS_FENCE, FACADE_FORTRESS, STONE_PLAZA, SOUTH_POOL, FACADE_ACTIVITY, FACADE_HUIWEN,
    FACADE_HUIWEN_RED, FACADE_HUIXING, FACADE_HUIXING_CORE, FACADE_HUIXING_PODIUM, HUIXING_ROOF,
    FACADE_HUIZHI, HUIZHI_ENTRANCE, FACADE_ZHIYI_VENT, FACADE_ZHIYI_PODIUM,
    STUDIO_SIGN, FACADE_ZHILI_SIDE, ZHILI_A_SIGN, ZHIGONG_LOUVER, ZHIGONG_SIGN, HUIYUAN_SIGN, HUIYUAN_MOTTO, YUANPING_RELIEF, YUANPING_SEAL, YUANPING_NAME, GOLF_DISTANCE, NORTH_CITY_GROUND, HUIZI_ROOF, HUIZI_EQUIPMENT, FACADE_HUIYAN, STADIUM_SURFACE, STADIUM_SEAT, ZHIYUAN_WORDS, ZHIYUAN_BASE, CANTEEN_SIGN, DUJUAN_BOARDWALK, CAMPUS_ASPHALT,
    QIAOYUAN_GARDEN_WALK, QIAOYUAN_BRICK, QIAOYUAN_GARDEN_WORDS, XIYUAN_SIGNS, XIYUAN_FACADE, XIYUAN_PAVING, XIYUAN_WINDOW, MANNER_WALL, CAMPUS_SIDEWALK, SHUTTLE_SIGN, WENSHAN_ANCIENT_STONE, SWAN_FEATHERS, KAIFENG_TILE, ZHOUNAN_ZHAI_TILE, YUANPING_ENTRY_PAVING, STADIUM_ENTRY_PAVING, NORTH_LIBRARY_ENTRY_PAVING, NORTH_LIBRARY_FORECOURT, AVATAR_PALETTE, TEXTURE_COUNT };

const char* textureFiles[TREE_BARK] = {"white", "concrete", "stone", "paving", "grass", "glass", "water", "huidian", "huizhi"};

// 先校验并解码，首次被可见物体使用时才传到显存。查看地图期间分批预热。
// 阴影通道只需要带透明裁切的纹理，不读取不可见的立面、地面和标牌。
class CampusMaterials {
    std::array<TextureSlot,TEXTURE_COUNT> slots;
    size_t next=0;
    void add(int i,const std::string& path,bool ground=false) {
        slots[i].prepare(path,false,ground);
    }
    void addRgba(int i,const std::string& path,bool palette=false) {
        slots[i].prepare(path,true,false,palette);
    }
public:
    void prepare() {
        for (int i = 0; i < TREE_BARK; ++i)
            add(i,std::string("assets/") + textureFiles[i] + ".ppm",i==GRASS || i==PAVING || i==STONE);
        addRgba(TREE_BARK,"assets/tree-bark.rgba");
        addRgba(TREE_LEAVES,"assets/tree-leaves.rgba");
        addRgba(PALM_ATLAS,"assets/palm.rgba",true);
        addRgba(TREE_CANOPY,"assets/campus-canopy.rgba");
        addRgba(TREE_CLUSTER,"assets/campus-leaf-cluster.rgba");
        add(CAMPUS_GROUND,"assets/campus-ground.ppm",true);
        add(FACADE_CREAM,"assets/facade-cream.ppm");
        add(FACADE_RED,"assets/facade-red.ppm");
        add(FACADE_HUIYAN,"assets/facade-huiyan.ppm");
        add(STADIUM_SURFACE,"assets/stadium-surface.ppm");
        add(STADIUM_ENTRY_PAVING,"assets/stadium-entry-paving.ppm");
        add(NORTH_LIBRARY_ENTRY_PAVING,"assets/north-library-entry-paving.ppm");
        add(NORTH_LIBRARY_FORECOURT,"assets/north-library-forecourt.ppm");
        add(STADIUM_SEAT,"assets/stadium-seat.ppm");
        add(FACADE_CITY,"assets/facade-city.ppm");
        add(FACADE_STRIP,"assets/facade-strip.ppm");
        add(FACADE_PERFORATED,"assets/facade-perforated.ppm");
        add(FACADE_TENG,"assets/facade-teng.ppm");
        add(FACADE_ATRIUM,"assets/facade-atrium.ppm");
        add(HUIYUAN_SIGN,"assets/huiyuan-sign.ppm");
        add(HUIYUAN_MOTTO,"assets/huiyuan-motto.ppm");
        add(ARCHIVE_SEAL,"assets/archive-seal.ppm");
        add(BASKETBALL_COURT,"assets/basketball-court.ppm");
        add(TENNIS_COURT,"assets/tennis-court.ppm");
        add(SUNDIAL_FACE,"assets/sundial-face.ppm");
        add(SUNDIAL_STONE,"assets/sundial-stone.ppm");
        add(FACADE_QIAOMU,"assets/facade-qiaomu.ppm");
        add(FACADE_QIAOSEN,"assets/facade-qiaosen.ppm");
        add(FACADE_ZHAI,"assets/facade-zhai.ppm");
        add(FACADE_GATE,"assets/facade-gate.ppm");
        add(GATE_SIGN,"assets/gate-sign.ppm");
        add(GATE_ADDRESS,"assets/gate-address.ppm");
        addRgba(ZHIYUAN_WORDS,"assets/zhiyuan-sign-words.rgba");
        add(ZHIYUAN_BASE,"assets/zhiyuan-sign-base.ppm");
        addRgba(SPORTS_FENCE,"assets/sports-fence.rgba");
        add(FACADE_FORTRESS,"assets/facade-stone-fortress.ppm");
        add(STONE_PLAZA,"assets/stone-plaza.ppm");
        add(SOUTH_POOL,"assets/south-pool.ppm");
        add(YUANPING_RELIEF,"assets/yuanping-relief.ppm");
        add(YUANPING_SEAL,"assets/yuanping-seal.ppm");
        add(YUANPING_NAME,"assets/yuanping-name.ppm");
        add(YUANPING_ENTRY_PAVING,"assets/yuanping-entry-paving.ppm");
        add(GOLF_DISTANCE,"assets/golf-distance.ppm");
        add(NORTH_CITY_GROUND,"assets/campus-north-city-ground.ppm");
        add(HUIZI_ROOF,"assets/huizi-roof.ppm");
        add(HUIZI_EQUIPMENT,"assets/huizi-equipment.ppm");
        add(FACADE_ACTIVITY,"assets/facade-activity-red.ppm");
        add(FACADE_HUIWEN,"assets/facade-huiwen.ppm");
        add(FACADE_HUIWEN_RED,"assets/facade-huiwen-red.ppm");
        add(FACADE_HUIXING,"assets/facade-huixing.ppm");
        add(FACADE_HUIXING_CORE,"assets/facade-huixing-core.ppm");
        add(FACADE_HUIXING_PODIUM,"assets/facade-huixing-podium.ppm");
        add(HUIXING_ROOF,"assets/huixing-podium-roof.ppm");
        add(FACADE_HUIZHI,"assets/facade-huizhi.ppm");
        add(HUIZHI_ENTRANCE,"assets/huizhi-entrance.ppm");
        add(FACADE_ZHIYI_VENT,"assets/facade-zhiyi-vent.ppm");
        add(FACADE_ZHIYI_PODIUM,"assets/facade-zhiyi-podium.ppm");
        add(STUDIO_SIGN,"assets/studio-sign.ppm");
        add(FACADE_ZHILI_SIDE,"assets/facade-zhili-side.ppm");
        add(ZHILI_A_SIGN,"assets/zhili-a-sign.ppm");
        add(ZHIGONG_LOUVER,"assets/zhigong-louver.ppm");
        add(ZHIGONG_SIGN,"assets/zhigong-sign.ppm");
        add(CANTEEN_SIGN,"assets/canteen-sign.ppm");
        add(DUJUAN_BOARDWALK,"assets/dujuan-boardwalk.ppm");
        add(CAMPUS_ASPHALT,"assets/campus-asphalt.ppm",true);
        add(QIAOYUAN_GARDEN_WALK,"assets/qiaoyuan-garden-walk.ppm");
        add(QIAOYUAN_BRICK,"assets/qiaoyuan-brick.ppm");
        addRgba(QIAOYUAN_GARDEN_WORDS,"assets/qiaoyuan-garden-words.rgba");
        add(XIYUAN_SIGNS,"assets/xiyuan-shop-signs.ppm");
        add(XIYUAN_FACADE,"assets/facade-xiyuan.ppm");
        add(XIYUAN_PAVING,"assets/xiyuan-paving.ppm");
        add(XIYUAN_WINDOW,"assets/xiyuan-store-window.ppm");
        add(MANNER_WALL,"assets/xiyuan-manner-wall.ppm");
        add(CAMPUS_SIDEWALK,"assets/campus-sidewalk.ppm",true);
        add(AVATAR_PALETTE,"assets/avatar/student.ppm",true);
        add(ZHOUNAN_ZHAI_TILE,"assets/zhounan-zhai-tile.ppm");
        add(SHUTTLE_SIGN,"assets/shuttle-sign.ppm");
        add(WENSHAN_ANCIENT_STONE,"assets/wenshan-ancient-stone.ppm");
        add(SWAN_FEATHERS,"assets/wenshan-swan-feathers.ppm");
        add(KAIFENG_TILE,"assets/kaifeng-tiles.ppm");
        for (const auto& s:slots) if (!s.prepared()) throw std::logic_error("Missing campus texture");
    }
    GLuint operator[](size_t index) { return slots[index].get(); }
    bool warm() {
        if (next==slots.size()) return false;
        glActiveTexture(GL_TEXTURE0);
        const double until=glfwGetTime()+.006;
        while (next<slots.size() && glfwGetTime()<until) {
            (void)(*this)[next];
            ++next;
        }
        return next<slots.size();
    }
};
