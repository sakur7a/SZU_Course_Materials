#pragma once
// 教学楼、广场、校门等细部与动态物体的组合绘制。
glm::mat4 moved(const glm::mat4& m, float x, float y, float z) { return glm::translate(m, glm::vec3(x,y,z)); }
glm::mat4 scaled(const glm::mat4& m, float x, float y, float z) { return glm::scale(m, glm::vec3(x,y,z)); }
glm::mat4 turned(const glm::mat4& m, float degrees, float x, float y, float z) { return glm::rotate(m, glm::radians(degrees), glm::vec3(x,y,z)); }

void box(Renderer& r, const glm::mat4& parent, glm::vec3 p, glm::vec3 size, Texture tex,
         glm::vec3 color = glm::vec3(1), glm::vec2 repeat = glm::vec2(1)) {
    r.draw(r.cube, scaled(glm::translate(parent,p),size.x,size.y,size.z), tex, color, repeat);
}
void cylinder(Renderer& r, const glm::mat4& parent, glm::vec3 p, glm::vec3 size, Texture tex,
              glm::vec3 color = glm::vec3(1), int surface = 0) {
    r.draw(r.cylinder, scaled(glm::translate(parent,p),size.x,size.y,size.z), tex, color, glm::vec2(1), surface);
}

// 层次实例：校园 → 汇典楼 → 楼层 → 窗户 → 窗框，子构件继承全部父变换。
void northLibrary(Renderer& r, const glm::mat4& campus) {
    glm::mat4 building = campus;
    const glm::vec3 ivory(.94f,.96f,.94f), pale(.84f,.88f,.87f);
    // OSM 轮廓与早期图纸均接近 60 米方形；北馆总高参考校方 25 米数据。
    box(r,building,{0,-5,0},{60,10,60},STONE,{.83f,.85f,.82f});
    box(r,building,{0,.12f,0},{60.4f,.24f,60.4f},STONE);
    // 上部书库由立柱抬起，首层幕墙退到柱列后方，形成照片中通透的入口灰空间。
    // 门前幕墙拆为面板，中央净开口与独立门框对齐，避免把门框叠在实玻璃盒上。
    const float doorHalf=2.2f;
    for (int side=-1;side<=1;side+=2) {
        box(r,building,{side*(24+doorHalf)*.5f,1.875f,22.42f},{24-doorHalf,3.75f,.16f},GLASS,{.48f,.57f,.58f},{5.5f,1});
        box(r,building,{side*24.0f,1.875f,8},{.16f,3.75f,29},GLASS,{.48f,.57f,.58f},{7,1});
    }
    box(r,building,{0,3.345f,22.42f},{4.4f,.81f,.16f},GLASS,{.48f,.57f,.58f},{1,1});
    box(r,building,{0,1.875f,-6.5f},{48,3.75f,.16f},GLASS,{.48f,.57f,.58f},{12,1});
    for (int i=-4;i<=4;++i)
        box(r,building,{i*6.5f,2.17f,27.5f},{.65f,4.34f,.65f},CONCRETE,pale);
    for (int side=-1;side<=1;side+=2)
        for (int i=-2;i<=2;++i)
            box(r,building,{side*28.5f,2.17f,i*10.0f},{.65f,4.34f,.65f},CONCRETE,pale);
    // 二层平台与门前外挑平台：两侧真实连廊在生成网格中与此标高接合。
    // 二层板与U形侧梯的开口已由同一局部生成器制作，稍后以world网格绘制。
    box(r,building,{0,4.72f,39.3f},{35,.75f,.38f},CONCRETE,ivory);
    box(r,building,{0,5.12f,39.25f},{34,.10f,.55f},GRASS,{.78f,.94f,.72f});
    box(r,building,{0,4.63f,39.52f},{12,.65f,.10f},HUIDIAN);

    // 入口柱延续至三层底，侧梯和路线均避开此柱列。
    for (int i=-4;i<=4;++i)
        box(r,building,{i*6.5f,6.15f,27.5f},{.65f,3.6f,.65f},CONCRETE,pale);
    // 二层两侧保留门洞与地图连廊相接；三层以上为封闭的方形书库外壳。
    box(r,building,{0,15.8f,0},{59.2f,15.7f,59.2f},GLASS,{.73f,.81f,.84f},{15,4});
    for (int side=-1;side<=1;side+=2) {
        if (side<0) box(r,building,{0,6.15f,-29.6f},{59.2f,3.6f,.16f},GLASS,{.73f,.81f,.84f},{15,1});
        else {
            for (int wing=-1;wing<=1;wing+=2)
                box(r,building,{wing*(29.6f+doorHalf)*.5f,6.15f,22.42f},{29.6f-doorHalf,3.6f,.16f},GLASS,{.73f,.81f,.84f},{7,1});
            box(r,building,{0,7.55f,22.42f},{4.4f,.80f,.16f},GLASS,{.73f,.81f,.84f},{1,1});
        }
        box(r,building,{side*29.6f,6.15f,-7.8f},{.16f,3.6f,43.6f},GLASS,{.73f,.81f,.84f},{11,1});
        box(r,building,{side*29.6f,6.15f,21.25f},{.16f,3.6f,2.5f},GLASS,{.73f,.81f,.84f},{1,1});
    }
    box(r,building,{0,23.8f,0},{60,.30f,60},CONCRETE,ivory);
    // 航拍和用户模型均可见分段屋顶围护与中央深色采光面；尺寸为视觉估计。
    box(r,building,{0,23.99f,-3},{17,.08f,10},GLASS,{.46f,.55f,.58f},{5,3});
    for (int side=-1;side<=1;side+=2) {
        box(r,building,{side*9.2f,24.35f,-3},{.45f,.95f,11.4f},CONCRETE,pale);
        box(r,building,{0,24.35f,-3+side*5.5f},{18.8f,.95f,.45f},CONCRETE,pale);
    }
    box(r,building,{0,24.35f,-18.0f},{22,1.1f,2.2f},CONCRETE,pale);
    box(r,building,{0,24.35f,10.8f},{22,1.1f,2.2f},CONCRETE,pale);
    // 四面均为凸出的白色窗间墙，窄窗随楼层分格。
    for (int i=0;i<16;++i) {
        float p=-28.2f+i*(56.4f/15.0f);
        for (int side=-1;side<=1;side+=2) {
            box(r,building,{p,side>0 ? 15.8f : 14.0f,side*29.65f},
                {2.30f,side>0 ? 15.7f : 19.3f,.40f},CONCRETE,ivory,{1,5});
            box(r,building,{side*29.65f,15.8f,p},{.40f,15.7f,2.30f},CONCRETE,ivory,{1,4});
            if (p < 13.0f || p > 20.8f)
                box(r,building,{side*29.65f,6.15f,p},{.40f,3.6f,2.30f},CONCRETE,ivory);
        }
    }
    // 窗框局部网格继承校园与北馆的层次变换。
    r.draw(r.northLibraryWindows,building,WHITE,{.72f,.75f,.73f});
}

// 南馆以玻璃幕墙、白色竖框和左右错落的体块为主要特征。
void southLibrary(Renderer& r, const glm::mat4& campus) {
    glm::mat4 building = turned(campus, 180, 0,1,0);
    glm::vec3 ivory(1.18f,1.18f,1.13f), rail(.93f,.96f,.91f);
    box(r,building,{0,-4,0},{36,8,15},STONE,{.83f,.85f,.82f});
    box(r, building, {0,.35f,0}, {37,.7f,16}, STONE);
    for (int side = 0; side < 2; ++side) {
        float x = side == 0 ? -6.4f : 13.5f;
        float width = side == 0 ? 22.0f : 8.0f;
        int columns = side == 0 ? 11 : 4;
        glm::mat4 block = moved(building,x,0,0);
        box(r, block, {0,7.3f,0}, {width,13.6f,12}, CONCRETE, ivory);
        box(r, block, {0,7.4f,6.08f}, {width-.6f,12.2f,.18f}, FACADE_HUIZHI, glm::vec3(1.50f), {float(columns),1});
        box(r, block, {0,7.4f,-6.08f}, {width-.6f,12.2f,.18f}, FACADE_HUIZHI, glm::vec3(1.50f), {float(columns),1});
        box(r, block, {0,14.25f,0}, {width+.2f,.4f,12.4f}, CONCRETE, ivory);
        for (int i = 0; i <= columns; ++i) {
            float offset = -width*.5f + .35f + i * ((width-.7f)/columns);
            box(r, block, {offset,7.4f,6.2f}, {.16f,12.4f,.24f}, CONCRETE, ivory);
            box(r, block, {offset,7.4f,-6.2f}, {.16f,12.4f,.24f}, CONCRETE, ivory);
        }
        for (int floor = 0; floor <= 5; ++floor) {
            glm::mat4 level = moved(block,0,1.3f + floor*2.45f,6.22f);
            box(r, level, {0,0,0}, {width-.5f,.16f,.25f}, CONCRETE, rail);
            box(r, block, {0,1.3f + floor*2.45f,-6.22f}, {width-.5f,.16f,.25f}, CONCRETE, rail);
        }
        for (int sideFace=-1; sideFace<=1; sideFace+=2) {
            box(r, block, {sideFace*(width*.5f+.06f),7.4f,0}, {.18f,12.2f,11.3f}, FACADE_HUIZHI, glm::vec3(1.50f), {5,1});
            for (int floor=0; floor<=5; ++floor)
                box(r, block, {sideFace*(width*.5f+.16f),1.3f+floor*2.45f,0}, {.25f,.16f,11.4f}, CONCRETE, rail);
            for (int j=-2; j<=2; ++j)
                box(r, block, {sideFace*(width*.5f+.16f),7.4f,j*2.1f}, {.25f,12.2f,.16f}, CONCRETE, ivory);
        }
    }
    // 中部为低层入口，上方两层跨接走廊与透明栏杆保留开放庭院。
    box(r, building, {7.05f,2.2f,0}, {5.3f,3.7f,9}, GLASS, {.73f,.84f,.83f},{3,1});
    box(r, building, {7.05f,4.2f,0}, {5.3f,.4f,11.8f}, CONCRETE, ivory);
    for (float level : {8.0f,13.55f}) {
        box(r,building,{7.05f,level,0},{5.3f,.28f,7.2f},CONCRETE,ivory);
        for (int face=-1;face<=1;face+=2) {
            box(r,building,{7.05f,level+1.0f,face*3.48f},{5.3f,.07f,.07f},WHITE,rail);
            for (int post=0;post<=4;++post)
                box(r,building,{4.45f+post*1.3f,level+.5f,face*3.48f},{.06f,1.0f,.07f},WHITE,rail);
        }
    }
    // 航拍可见的屋顶机房和入口前出挑雨棚。
    box(r,building,{-7,14.7f,-2.5f},{7.5f,.9f,4.5f},CONCRETE,ivory);
    box(r,building,{13.5f,14.7f,-1.7f},{5,.9f,3.5f},CONCRETE,ivory);
    box(r,building,{-3.5f,3.8f,7.2f},{15,.26f,2.0f},CONCRETE,ivory);
    box(r, building, {7.05f,2.55f,4.58f}, {4.8f,1.15f,.10f}, HUIZHI_ENTRANCE,glm::vec3(1.30f));
    // 入口照片中台阶上有矩形花池，尺寸和种植方式按外观近似。
    box(r,building,{7.05f,.70f,7.8f},{4.8f,.65f,1.25f},STONE,{.90f,.90f,.86f});
    box(r,building,{7.05f,1.06f,7.8f},{4.55f,.25f,1.02f},WHITE,{.35f,.49f,.24f});
    for (int i = 0; i < 5; ++i)
        box(r, building, {7.05f,.12f+i*.12f,8.5f-i*.35f}, {11,.22f,2.0f}, STONE);
}

// 一段汇星楼外墙；不同立面分段保留真实的空中花园洞口。
void huixingWall(Renderer& r, const glm::mat4& parent, bool alongX, float fixed,
                 float start, float end, float bottom, float top) {
    float length=end-start, height=top-bottom, middle=(start+end)*.5f;
    glm::vec3 position=alongX ? glm::vec3(middle,(bottom+top)*.5f,fixed)
                             : glm::vec3(fixed,(bottom+top)*.5f,middle);
    glm::vec3 size=alongX ? glm::vec3(length,height,2.4f) : glm::vec3(2.4f,height,length);
    box(r,parent,position,size,FACADE_HUIXING,glm::vec3(1),{length/6.0f,height/4.3f});
}

// 汇星楼：15 层主体、错层空中花园和玻璃交通筒；95 米来自建筑设计院资料。
void huixing(Renderer& r, const glm::mat4& campus) {
    const glm::vec3 light(.91f,.92f,.88f), trim(.69f,.72f,.68f);
    const float base=8.0f, roofY=72.5f, floorH=4.3f;
    // SKP 与实景均显示主体接近方形：东西两面为较窄的低洞口，
    // 南北两面为较宽的高洞口；具体标高和朝向仍按参考资料近似。
    const float half=26.4f, wall=2.4f, outer=half-wall*.5f;
    const float lowBottom=base+4*floorH, lowTop=base+10*floorH;
    const float highBottom=base+9*floorH, highTop=base+12*floorH;

    // 台地形裙房与屋顶采光带；其高差、格栅密度根据照片估计。
    box(r,campus,{0,1.4f,0},{106,5.2f,62},FACADE_HUIXING_PODIUM,glm::vec3(1),{18,1});
    box(r,campus,{0,4.07f,0},{106,.14f,62},HUIXING_ROOF,glm::vec3(1),{18,4});
    box(r,campus,{0,4.12f,30.8f},{106,.30f,.35f},CONCRETE,light);
    box(r,campus,{0,4.12f,-30.8f},{106,.30f,.35f},CONCRETE,light);
    box(r,campus,{52.8f,4.12f,0},{.35f,.30f,62},CONCRETE,light);
    box(r,campus,{-52.8f,4.12f,0},{.35f,.30f,62},CONCRETE,light);
    box(r,campus,{-2.5f,1.2f,-31.08f},{12,3.0f,.12f},GLASS,{.56f,.68f,.67f},{4,1});

    // 塔楼退后的首层、柱子和楼板，形成近景可见的架空入口。
    box(r,campus,{0,6.0f,0},{39,3.7f,37},FACADE_HUIXING_CORE,{.74f,.83f,.80f},{12,1});
    for (int x=-2;x<=2;++x) for (int z=-1;z<=1;z+=2)
        box(r,campus,{x*10.0f,6.0f,z*24.1f},{1.6f,3.8f,1.6f},CONCRETE,light);
    box(r,campus,{0,7.95f,0},{52.8f,.45f,52.8f},CONCRETE,light);

    // 不同立面保留错层洞口，近似宽度和高度参照用户模型及设计院照片。
    for (int sign=-1;sign<=1;sign+=2) {
        float z=sign*outer;
        huixingWall(r,campus,true,z,-half,half,base,highBottom);
        huixingWall(r,campus,true,z,-half,half,highTop,roofY);
        huixingWall(r,campus,true,z,-half,-16.8f,highBottom,highTop);
        huixingWall(r,campus,true,z,16.8f,half,highBottom,highTop);
        float x=sign*outer;
        huixingWall(r,campus,false,x,-half,half,base,lowBottom);
        huixingWall(r,campus,false,x,-half,half,lowTop,roofY);
        huixingWall(r,campus,false,x,-half,-12.0f,lowBottom,lowTop);
        huixingWall(r,campus,false,x,12.0f,half,lowBottom,lowTop);

        // 洞口不只是外墙上的一张空框：设置通向中庭的侧壁、天花及平台。
        for (int side=-1;side<=1;side+=2) {
            box(r,campus,{sign*21.45f,(lowBottom+lowTop)*.5f,side*12.0f},
                {9.9f,lowTop-lowBottom,.24f},CONCRETE,light);
            box(r,campus,{side*16.8f,(highBottom+highTop)*.5f,sign*19.8f},
                {.24f,highTop-highBottom,13.2f},CONCRETE,light);
        }
        box(r,campus,{sign*15.9f,lowBottom,0},{21.0f,.38f,24},CONCRETE,light);
        box(r,campus,{sign*21.45f,lowTop,0},{9.9f,.28f,24},CONCRETE,light);
        box(r,campus,{0,highBottom,sign*19.8f},{33.6f,.38f,13.2f},CONCRETE,light);
        box(r,campus,{0,highTop,sign*19.8f},{33.6f,.28f,13.2f},CONCRETE,light);
        box(r,campus,{sign*26.42f,lowBottom+1,0},{.10f,.10f,24},WHITE,trim);
        box(r,campus,{0,highBottom+1,sign*26.42f},{33.6f,.10f,.10f},WHITE,trim);
        for (int i=-3;i<=3;++i) {
            box(r,campus,{sign*26.42f,lowBottom+.5f,i*4.0f},{.10f,1.0f,.10f},WHITE,trim);
            box(r,campus,{i*5.6f,highBottom+.5f,sign*26.42f},{.10f,1.0f,.10f},WHITE,trim);
        }
        // “日”字形的内院立面可从低洞口望见，窗带与外立面连续。
        for (int side=-1;side<=1;side+=2)
            huixingWall(r,campus,true,side*13.2f,std::min(sign*6.2f,sign*16.5f),
                        std::max(sign*6.2f,sign*16.5f),base,highBottom);
        huixingWall(r,campus,false,sign*16.5f,-13.2f,13.2f,base,lowBottom);
        huixingWall(r,campus,false,sign*16.5f,-13.2f,13.2f,lowTop,roofY);
    }
    // 中央玻璃交通筒位于地图记录的独立分部；立面与屋顶框架分别处理。
    box(r,campus,{-.51f,(base+roofY)*.5f,1.53f},{12.44f,roofY-base,24.17f},
        FACADE_HUIXING_CORE,{.90f,.95f,.92f},{8,16});
    for (int sign=-1;sign<=1;sign+=2) {
        box(r,campus,{sign*21.6f,roofY,0},{9.6f,.42f,52.8f},CONCRETE,light);
        box(r,campus,{0,roofY,sign*19.8f},{33.6f,.42f,13.2f},CONCRETE,light);
        for (int other=-1;other<=1;other+=2)
            box(r,campus,{sign*21.0f,roofY+.8f,other*16.0f},{4,1.6f,4},CONCRETE,light);
    }
    // 塔内设备实体低于外层钢架；顶部留空以表现照片中可透光的框架。
    box(r,campus,{-.51f,80.0f,1.53f},{7.8f,15.0f,11.8f},CONCRETE,{.70f,.74f,.70f});
    r.draw(r.huixingFrame,campus,WHITE,{.31f,.37f,.36f});

}

void tree(Renderer& r, const glm::mat4& scene, float x, float z, float scale, int variant) {
    // 树干和枝叶共用程序生成的分叉位置，树皮与叶簇沿用 CC0 材质。
    // 单棵树不读取实例缓冲；俯瞰时近处实例可能为空，必须暂停对应顶点属性。
    const Mesh* parts[]={&r.treeBark,&r.treeLeaves,&r.nearLeafCards};
    for (int i=0;i<3;++i) { glBindVertexArray(parts[i]->vao); glDisableVertexAttribArray(3); }
    glm::mat4 root = turned(moved(scene,x,.13f,z),variant*43.0f,0,1,0);
    root = scaled(root,scale*.68f,scale*.68f,scale*.68f);
    r.draw(r.treeBark,root,TREE_BARK,glm::vec3(.68f,.83f,.88f));
    float shade = .87f + .035f * (variant % 4);
    r.draw(r.treeLeaves,root,TREE_CLUSTER,glm::vec3(shade*.83f,.91f,shade*.80f),glm::vec2(1),2);
    r.draw(r.nearLeafCards,root,TREE_CLUSTER,glm::vec3(shade*.83f,.91f,shade*.80f),glm::vec2(1),2);
    for (int i=0;i<3;++i) { glBindVertexArray(parts[i]->vao); glEnableVertexAttribArray(3); }
    glBindVertexArray(0);
}

void palm(Renderer& r, const glm::mat4& scene, float x, float z, float height, int seed) {
    // 棕榈网格来自 Quaternius 的 CC0 Pirate Kit，按场景尺度缩放。
    glm::mat4 root = turned(moved(scene,x,0,z),seed*27.0f,0,1,0);
    float scale = height / 2.69f;
    r.draw(r.palmMesh,scaled(root,scale*.64f,scale,scale*.64f),PALM_ATLAS,glm::vec3(1));
}

void royalPalm(Renderer& r, const glm::mat4& scene, float x, float z, float height, int seed) {
    // 南馆入口两侧为细长的棕榈行道树，叶片采用轻量程序网格。
    glm::mat4 root=turned(moved(scene,x,r.heights.at(x,z),z),seed*31.0f,0,1,0);
    // 基部膨大、上段收细的灰色树干及绿色冠鞘。
    cylinder(r,root,{0,.28f,0},{.39f,.79f,.39f},CONCRETE,{.66f,.65f,.56f});
    r.draw(r.cylinder,scaled(moved(root,0,(height-.65f)*.5f,0),.295f,height-.65f,.295f),
           CONCRETE,{.76f,.77f,.71f},{1,height*.8f},PALM_BARK);
    cylinder(r,root,{0,height-.36f,0},{.27f,.86f,.27f},WHITE,{.37f,.51f,.21f});
    r.draw(r.royalPalmLeaves,moved(root,0,height,0),WHITE,{.24f,.39f,.19f},glm::vec2(1),2);
}

// 浑天仪中的环依次继承雕塑整体、用户旋转和各自倾角。
// 固定的路面、池壁、基座和喷嘴只参加静态投影，避免每次转动都重绘整座广场。
void fountainBase(Renderer& r,const glm::mat4& plaza){
    auto& f=r.fountain;
    r.draw(f.paving,plaza,WHITE,{1,1,1},{1,1},PLAZA_PAVERS);
    r.draw(f.cap,plaza,WHITE,{1,1,1},{1,1},BASIN_RIM);
    r.draw(f.stone,plaza,WHITE,{1,1,1},{1,1},POLISHED_GRANITE);
    r.draw(f.spoutsMesh,plaza,WHITE,{.48f,.49f,.46f},{1,1},ANODIZED_FRAME);
    r.draw(r.cylinder,scaled(moved(plaza,0,.215f,0),6.54f,.042f,6.54f),WHITE,{1,1,1},{1,1},POOL_TILE);
    r.draw(r.cylinder,scaled(moved(plaza,0,1.15f,0),.137f,.43f,.137f),WHITE,{.75f,.59f,.32f},{1,1},ANODIZED_FRAME);
    r.draw(r.cylinder,scaled(moved(plaza,0,.982f,0),.412f,.068f,.412f),WHITE,{.64f,.51f,.33f},{1,1},ANODIZED_FRAME);
}

// 场景根 → 广场 → 台座 → 转台 → 子午环 → 水平环 → 倾斜环 → 轴端。
void armillary(Renderer& r,const glm::mat4& plaza,const State& s) {
    const tianren::Frames f(plaza,s.armillaryAngle);
    r.draw(r.fountain.hoop,f.meridian,WHITE,{1,1,1},{1,1},BRUSHED_BRONZE);
    r.draw(r.fountain.thin,turned(f.meridian,90,0,1,0),WHITE,{.92f,.91f,.88f},{1,1},BRUSHED_BRONZE);
    r.draw(r.fountain.equator,f.equator,WHITE,{1,1,1},{1,1},BRUSHED_BRONZE);
    r.draw(r.fountain.inner,f.tilted,WHITE,{1.06f,1.04f,1},{1,1},BRUSHED_BRONZE);
    for(int side:{-1,1}){
        auto hub=side>0?f.axle:glm::translate(f.tilted,glm::vec3(-1.267f,0,0));
        r.draw(r.cylinder,scaled(turned(moved(hub,.105f*side,0,0),90,0,0,1),.104f,.26f,.104f),
               WHITE,{.66f,.55f,.37f},{1,1},ANODIZED_FRAME);
        r.draw(r.sphere,scaled(hub,.16f,.16f,.16f),WHITE,{.80f,.67f,.47f},{1,1},ANODIZED_FRAME);
    }
}

// 水面参加深度遮挡但不作为实体投影。喷流以透明混合画在水面和金属之后。
void fountainWater(Renderer& r,const glm::mat4& plaza,const State& s) {
    if(r.depthPass || r.reflectionPass)return;
    auto& f=r.fountain;
    const bool measuring=r.fountainMirror.beginVisibilityQuery();
    r.draw(r.fountainMirror.mesh,plaza,WHITE,{1,1,1},{1,1},FOUNTAIN_WATER);
    if(measuring)r.fountainMirror.endVisibilityQuery();
    if(glm::distance(s.position,glm::vec3(plaza[3]))>175.f)return;
    glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);glDepthMask(GL_FALSE);
    r.draw(f.jetsMesh,plaza,WHITE,{1,1,1},{1,1},FOUNTAIN_JET);
    if(glm::distance(s.position,glm::vec3(plaza[3]))<75.f)
        r.draw(f.drops,plaza,WHITE,{1,1,1},{1,1},FOUNTAIN_DROP);
    glDepthMask(GL_TRUE);glDisable(GL_BLEND);
}

// 独立小巴模型沿地图路段移动；车体、车轮与轮毂保持层级变换。
void bus(Renderer& r, const glm::mat4& campus, const State& s) {
    ShuttlePose pose=r.shuttleRoute.pose(s.busDistance,r.heights);
    glm::mat4 vehicle=moved(campus,pose.position.x,pose.position.y,pose.position.z);
    vehicle=turned(turned(turned(vehicle,pose.yaw,0,1,0),pose.pitch,0,0,1),pose.roll,1,0,0);
    r.draw(r.shuttleBody,vehicle,WHITE,{.40f,.90f,.12f});
    r.draw(r.shuttleMetal,vehicle,WHITE,{.67f,.71f,.69f},{1,1},ANODIZED_FRAME);
    r.draw(r.shuttleInterior,vehicle,WHITE,{.20f,.23f,.22f});
    r.draw(r.shuttleSeats,vehicle,WHITE,{.13f,.29f,.65f});
    r.draw(r.shuttleGlass,vehicle,GLASS,{.69f,.83f,.82f});
    r.draw(r.shuttleLamps,vehicle,WHITE,{.96f,.93f,.76f},{1,1},LUMINAIRE);
    r.draw(r.shuttleSign,vehicle,SHUTTLE_SIGN,glm::vec3(1));
    for (int x=-1;x<=1;x+=2) for (int z=-1;z<=1;z+=2) {
        glm::mat4 wheel=moved(vehicle,x*1.61f,.32f,z*.83f);
        wheel=turned(wheel,-glm::degrees(s.busDistance/.32f),0,0,1);
        glm::mat4 axial=turned(wheel,90,1,0,0);
        cylinder(r,axial,{0,0,0},{.64f,.20f,.64f},WHITE,{.10f,.11f,.11f});
        cylinder(r,axial,{0,0,0},{.39f,.215f,.39f},WHITE,{.55f,.57f,.55f});
        box(r,wheel,{0,0,z*.115f},{.045f,.29f,.018f},WHITE,{.25f,.27f,.26f});
        box(r,wheel,{0,0,z*.115f},{.29f,.045f,.018f},WHITE,{.25f,.27f,.26f});
    }
}

// 湖面上各个个体共享同一组独立模型，但使用错开的相位与各自的层级变换。
void wenshanSwans(Renderer& r, const glm::mat4& root, const State& s) {
    for (int i=0;i<5;++i) {
        SwanPose pose=r.swanRoute.pose(s.swanTime,i);
        glm::mat4 bird=turned(moved(root,pose.position.x,pose.position.y,pose.position.z),pose.yaw,0,1,0);
        if (!r.depthPass) r.draw(r.swanWake,(i==0 || i==4) ? bird : scaled(bird,.68f,1,.68f),WHITE,{.48f,.69f,.58f});
        if (i==0 || i==4) {
            r.draw(r.swanAdult,bird,SWAN_FEATHERS,{.17f,.19f,.19f},{1,1},5);
            r.draw(r.swanFeather,bird,SWAN_FEATHERS,{.21f,.23f,.23f},{1,1},5);
            r.draw(r.swanBill,bird,WHITE,{.84f,.13f,.10f});
            r.draw(r.swanBillTip,bird,WHITE,{.89f,.84f,.75f});
            r.draw(r.swanAdultEye,bird,WHITE,{.42f,.12f,.10f});
        } else {
            r.draw(r.swanChick,bird,SWAN_FEATHERS,{.62f,.60f,.57f},{1,1},5);
            r.draw(r.swanChickWing,bird,SWAN_FEATHERS,{.69f,.67f,.64f},{1,1},5);
            r.draw(r.swanChickBill,bird,WHITE,{.32f,.28f,.26f});
            r.draw(r.swanChickEye,bird,WHITE,{.10f,.09f,.08f});
        }
    }
}

void kaifengDoorLeaves(Renderer& r,const glm::mat4& root,const State& s) {
    for (int side=0;side<2;++side) {
        glm::mat4 leaf=r.kaifengEntry.leaf(root,side!=0,s.kaifengDoor);
        r.draw(r.kaifengDoorGlass,leaf,GLASS,{.57f,.77f,.73f});
        r.draw(r.kaifengDoorFrame,leaf,WHITE,{.70f,.74f,.73f});
    }
}

// 凯风餐厅的壳体、楼梯、门廊和门扇分开绘制，以便独立调整与交互。
void kaifengCanteen(Renderer& r,const glm::mat4& root,const State& s,bool includeMoving) {
    if (r.buildings.kaifengAsset) {
        const auto geometry=includeMoving ? CampusAsset::Geometry::all : CampusAsset::Geometry::fixed;
        r.buildings.kaifengAsset->draw(r.depthPass ? r.depth : r.scene,r.depthPass,root,
                             s.kaifengDoor*r.buildings.kaifengAsset->maximumAngle(),"entry_glass",false,
                             {"paving","concrete","threshold"},3,geometry);
        return;
    }
    r.draw(r.kaifengShell,root,KAIFENG_TILE,glm::vec3(1));
    r.draw(r.kaifengRoof,root,CONCRETE,{.88f,.88f,.84f});
    r.draw(r.kaifengInterior,root,PAVING,{.92f,.91f,.86f});
    r.draw(r.kaifengFurniture,root,WHITE,{.48f,.32f,.20f});
    r.draw(r.kaifengWindows,root,GLASS,{.61f,.79f,.72f});
    r.draw(r.kaifengYellow,root,KAIFENG_TILE,{1.0f,.75f,.16f});
    r.draw(r.kaifengRed,root,KAIFENG_TILE,{.73f,.18f,.16f});
    r.draw(r.kaifengStairs,root,CONCRETE,{.84f,.79f,.73f});
    r.draw(r.kaifengApron,root,PAVING,{.91f,.89f,.83f});
    r.draw(r.kaifengFrame,root,WHITE,{.92f,.92f,.88f});
    r.draw(r.kaifengRail,root,WHITE,{.64f,.68f,.66f});
    if (includeMoving) kaifengDoorLeaves(r,root,s);
}

// 立德门参考外国语学院门前照片及 2022 年航拍；细部和具体尺寸为估计。
void lideGate(Renderer& r, const glm::mat4& gate) {
    const float centerHeight=r.heights.at(-410,-54);
    for (int side=-1;side<=1;side+=2) {
        // 分别贴合门柱处的粗地形，避免一侧漂浮或被坡地埋没。
        float ground=r.heights.at(-410,-54+side*13.0f)-centerHeight;
        glm::mat4 pier=moved(gate,0,ground,side*13.0f);
        if (side < 0) {
            // 北侧门柱的两片立墙与中部横梁形成可辨识的开口。
            box(r,pier,{0,6.2f,-1.8f},{4.5f,12.4f,2.3f},FACADE_GATE,glm::vec3(1),{1,4});
            box(r,pier,{1.2f,5.7f,1.8f},{4.5f,11.4f,2.3f},FACADE_GATE,glm::vec3(1),{1,4});
            box(r,pier,{.6f,6.4f,0},{5.7f,1.2f,5.8f},FACADE_GATE,glm::vec3(1));
        } else {
            // 航拍可见右侧高墙前后错开；沿入口方向保留两道窄片。
            box(r,pier,{0,6.5f,-.9f},{4.5f,13.0f,4.4f},FACADE_GATE,glm::vec3(1),{1,4});
            box(r,pier,{2.1f,6.0f,2.0f},{4.5f,12.0f,3.0f},FACADE_GATE,glm::vec3(1),{1,4});
            box(r,pier,{-2.28f,1.75f,0},{.12f,2.9f,1.10f},GATE_SIGN,glm::vec3(1));
            box(r,pier,{-2.30f,2.50f,2.15f},{.13f,.48f,.95f},GATE_ADDRESS,glm::vec3(1));
        }
        // 岗亭以横向分缝墙、朝外玻璃门窗和悬挑檐口构成，而非实心盒体。
        box(r,pier,{3.3f,1.55f,side*4.3f},{7.6f,3.1f,7.0f},FACADE_GATE,{.80f,.82f,.79f},{1,1});
        box(r,pier,{2.2f,3.30f,side*3.5f},{10.0f,.45f,10.5f},CONCRETE,{.81f,.83f,.80f});
        box(r,pier,{2.2f,3.07f,side*3.5f},{9.8f,.12f,10.3f},WHITE,{.39f,.41f,.40f});
        box(r,pier,{-.56f,1.60f,side*4.5f},{.10f,2.05f,5.0f},GLASS,{.47f,.59f,.61f},{3,1});
        box(r,pier,{-.63f,1.55f,side*4.5f},{.10f,2.05f,.09f},WHITE,{.33f,.35f,.34f});
        box(r,pier,{-.63f,.58f,side*4.5f},{.10f,.08f,5.05f},WHITE,{.33f,.35f,.34f});
        box(r,pier,{3.45f,1.55f,side*.75f},{4.0f,2.0f,.10f},GLASS,{.48f,.60f,.62f},{2,1});
    }
    // 入口中央小型交通岛及抬起的道闸，反映航拍中的分流设施；位置和数量近似。
    float islandY=r.heights.at(-404.5f,-54)-centerHeight;
    glm::mat4 island=moved(gate,5.5f,islandY,0);
    box(r,island,{0,.15f,0},{6.8f,.30f,2.0f},CONCRETE,{.78f,.79f,.75f});
    box(r,island,{1.4f,.70f,0},{1.65f,1.1f,1.30f},WHITE,{.74f,.76f,.73f});
    box(r,island,{1.4f,1.45f,0},{1.4f,.9f,1.18f},GLASS,{.43f,.57f,.61f});
    box(r,island,{1.4f,1.97f,0},{1.8f,.15f,1.5f},CONCRETE,{.73f,.75f,.73f});
    for (int side=-1;side<=1;side+=2) {
        glm::mat4 barrier=moved(island,-1.5f,0,side*.78f);
        box(r,barrier,{0,.58f,0},{.45f,1.0f,.42f},WHITE,{.25f,.40f,.51f});
        box(r,barrier,{0,2.35f,0},{.10f,2.8f,.10f},WHITE,{.92f,.92f,.88f});
        for (int i=0;i<3;++i)
            box(r,barrier,{0,1.30f+i*.85f,0},{.115f,.36f,.115f},WHITE,{.75f,.10f,.10f});
    }
}

// 立功门 2020 年照片可见圆弧玻璃岗亭、浅色下墙和不锈钢闸机。
// 卫星影像及 OSM 仅能确定入口区域；设施位置、尺度和现状均为近似。
void legongGate(Renderer& r, const glm::mat4& campus) {
    const float boothX=300.8f, boothZ=-678.0f;
    glm::mat4 booth=moved(campus,boothX,r.heights.at(boothX,boothZ),boothZ);
    // 人行入口铺装分段贴合坡面，近似照片中的硬质地面并连接地图人行道。
    for (int i=0;i<6;++i) {
        float z=-682.0f+i*1.4f;
        box(r,campus,{298.9f,r.heights.at(298.9f,z)+.07f,z},{11.4f,.10f,1.41f},
            PAVING,{.85f,.86f,.81f},{2,1});
    }
    cylinder(r,booth,{0,.08f,0},{6.5f,.16f,6.5f},CONCRETE,{.78f,.80f,.77f});
    cylinder(r,booth,{0,.72f,0},{5.9f,1.28f,5.9f},WHITE,{.84f,.85f,.82f});
    cylinder(r,booth,{0,2.20f,0},{5.9f,1.68f,5.9f},GLASS,{.63f,.76f,.74f});
    const glm::vec3 frame(.24f,.31f,.31f);
    for (float y : {1.39f,2.05f,3.03f})
        cylinder(r,booth,{0,y,0},{6.0f,.075f,6.0f},WHITE,frame);
    for (int i=0;i<12;++i) {
        float angle=i*2.0f*PI/12.0f;
        box(r,booth,{2.95f*cos(angle),2.19f,2.95f*sin(angle)},
            {.085f,1.65f,.085f},WHITE,frame);
    }
    cylinder(r,booth,{0,3.14f,0},{6.45f,.18f,6.45f},CONCRETE,{.84f,.86f,.83f});
    // 仅在道路旁的人行入口示意闸机与栏杆；保留机动车道及环校路交叉口。
    for (int i=0;i<3;++i) {
        float x=294.0f+i*1.55f, z=-679.5f;
        glm::mat4 lane=moved(campus,x,r.heights.at(x,z),z);
        box(r,lane,{0,.52f,0},{.32f,1.04f,1.50f},WHITE,{.58f,.63f,.62f});
        box(r,lane,{0,1.06f,-.08f},{.36f,.08f,.52f},WHITE,{.23f,.31f,.30f});
        box(r,lane,{0,.65f,-.76f},{.21f,.47f,.025f},WHITE,{.22f,.53f,.39f});
        if (i<2) box(r,lane,{.77f,.84f,.35f},{1.25f,.055f,.055f},WHITE,{.71f,.75f,.73f});
    }
    // 门禁两旁的金属扶栏是照片可见元素，栏杆段数为近似。
    for (float x : {293.5f,297.7f}) {
        for (float z : {-681.0f,-678.0f})
            box(r,campus,{x,r.heights.at(x,z)+.56f,z},{.06f,1.12f,.06f},WHITE,{.64f,.69f,.67f});
        for (float y : {.58f,1.10f})
            box(r,campus,{x,r.heights.at(x,-679.5f)+y,-679.5f},{.06f,.06f,3.05f},WHITE,{.64f,.69f,.67f});
    }
    // 入口交叉处航拍可辨斑马线；宽度、条数及地面位置按影像近似。
    for (int i=0;i<9;++i) {
        float x=276.7f,z=-686.5f+i*1.15f;
        box(r,campus,{x,r.heights.at(x,z)+.035f,z},{4.2f,.035f,.50f},WHITE,{.91f,.91f,.87f});
    }
}

// 2024 年立言门照片可见机动车分流岛、岗亭及蓝色门禁设备；尺寸按道路和照片估计。
void liyanGate(Renderer& r, const glm::mat4& campus) {
    glm::mat4 gate=turned(moved(campus,137.0f,r.heights.at(137,337),337.0f),43.0f,0,1,0);
    box(r,gate,{0,.12f,-1.0f},{1.8f,.24f,7.0f},CONCRETE,{.85f,.85f,.79f});
    box(r,gate,{0,1.15f,-1.1f},{1.55f,2.05f,1.7f},GLASS,{.63f,.72f,.69f});
    box(r,gate,{0,.55f,-1.1f},{1.62f,.85f,1.76f},WHITE,{.82f,.84f,.79f});
    box(r,gate,{0,2.22f,-1.1f},{1.90f,.18f,2.0f},CONCRETE,{.90f,.90f,.85f});
    for (int side=-1;side<=1;side+=2) {
        glm::mat4 island=moved(gate,side*5.1f,0,0);
        box(r,island,{0,.11f,0},{1.0f,.22f,5.6f},CONCRETE,{.89f,.80f,.50f});
        for (int i=-2;i<=2;++i)
            box(r,island,{0,.225f,i*1.0f},{1.02f,.015f,.40f},WHITE,{.20f,.22f,.20f});
        box(r,island,{0,.73f,-.5f},{.54f,1.22f,.65f},WHITE,{.10f,.28f,.57f});
        cylinder(r,island,{0,1.75f,-1.15f},{.08f,2.5f,.08f},WHITE,{.42f,.44f,.42f});
        box(r,island,{0,2.98f,-1.15f},{.25f,.34f,.18f},WHITE,{.77f,.80f,.78f});
        // 抬起道闸以保留可探索通道，实际通行状态可能随时变化。
        box(r,island,{0,2.05f,.8f},{.09f,2.8f,.09f},WHITE,{.91f,.91f,.86f});
        for (int k=0;k<3;++k)
            box(r,island,{0,1.1f+k*.85f,.8f},{.11f,.37f,.11f},WHITE,{.74f,.12f,.10f});
    }
    // 入口西侧的斑马线参考卫星影像；条数、宽度和具体点位均为近似。
    for (int i=-5;i<=5;++i)
        box(r,gate,{i*1.05f,.035f,8.3f},{.55f,.035f,3.0f},WHITE,{.91f,.91f,.86f});
}

// 致远门前场和交通岛依据 OSM 与航拍表达，门禁设备仅做尺度近似。
void zhiyuanGate(Renderer& r, const glm::mat4& campus) {
    glm::mat4 gate=turned(moved(campus,192.9f,r.heights.at(192.9f,394.8f),394.8f),42.0f,0,1,0);
    // 细分石板铺装独立于大幅地形贴图，地面近景仍能看清分缝。
    box(r,gate,{0,.035f,-.3f},{33.5f,.05f,20.5f},PAVING,{.88f,.90f,.87f},{4,2.5f});
    for (int side=-1;side<=1;side+=2) {
        glm::mat4 island=moved(gate,side*4.1f,0,0);
        box(r,island,{0,.12f,0},{1.1f,.24f,5.8f},CONCRETE,{.84f,.85f,.80f});
        box(r,island,{0,.72f,-.5f},{.52f,1.20f,.62f},WHITE,{.18f,.34f,.53f});
        cylinder(r,island,{0,1.65f,1.0f},{.08f,2.5f,.08f},WHITE,{.48f,.50f,.48f});
        box(r,island,{0,2.90f,1.0f},{.24f,.30f,.20f},WHITE,{.83f,.85f,.81f});
    }
    // 学校 2026 年通知拟安装防撞升降柱；柱数和位置为示意，默认降至地面。
    for (int i=-3;i<=3;++i)
        cylinder(r,gate,{i*1.15f,.075f,5.0f},{.19f,.10f,.19f},WHITE,{.59f,.63f,.62f});
}

// 草坪前红心及白色校名由程序造型和字体重绘，位置、尺寸依据照片近似。
void zhiyuanLawnSign(Renderer& r, const glm::mat4& campus) {
    glm::mat4 sign=turned(moved(campus,210.0f,r.heights.at(210,421.5f),421.5f),220.0f,0,1,0);
    r.draw(r.cube,scaled(moved(sign,0,.24f,0),4.05f,.48f,.48f),ZHIYUAN_BASE,
           glm::vec3(1.2f),glm::vec2(1),4);
    r.draw(r.heart,scaled(moved(sign,-1.45f,.99f,0),.52f,.52f,1.0f),WHITE,{.98f,.07f,.15f},glm::vec2(1),4);
    for (float x : {-.47f,.20f,.87f,1.54f})
        box(r,sign,{x,.58f,0},{.045f,.22f,.05f},WHITE,{.84f,.86f,.83f});
    r.draw(r.signPlane,scaled(moved(sign,.52f,.99f,.05f),2.85f,.95f,1),ZHIYUAN_WORDS,
           glm::vec3(1.25f),glm::vec2(1),4);
}

// 星空广场“仰望星空”：四根回收灯柱及四色造型按校史照片近似。
void starPlaza(Renderer& r, const glm::mat4& plaza) {
    cylinder(r,plaza,{0,.16f,0},{11.2f,.32f,11.2f},STONE,{.83f,.84f,.80f});
    cylinder(r,plaza,{0,.34f,0},{8.6f,.18f,8.6f},CONCRETE,{.89f,.90f,.85f});
    const glm::vec3 colors[]={{.12f,.14f,.14f},{.75f,.10f,.10f},{.93f,.68f,.08f},{.09f,.30f,.68f}};
    for (int i=0;i<4;++i) {
        glm::mat4 column=moved(plaza,(i%2 ? .5f : -.5f),.42f,-3.6f+i*2.4f);
        cylinder(r,column,{0,2.4f,0},{.42f,4.8f,.42f},WHITE,colors[i]);
        r.draw(r.sphere,scaled(moved(column,0,5.2f,0),1.14f,1.55f,1.14f),WHITE,colors[i]);
        cylinder(r,column,{0,6.15f,0},{.25f,.7f,.25f},WHITE,colors[i]);
        if (i==0 || i==3) {
            glm::mat4 ring=turned(moved(column,0,6.8f,0),90,0,0,1);
            r.draw(r.torus,scaled(ring,.82f,.82f,.82f),WHITE,colors[i]);
        } else {
            r.draw(r.sphere,scaled(moved(column,0,6.75f,0),.55f,.78f,.55f),WHITE,colors[i]);
        }
    }
}

glm::mat4 armillaryPlaza(Renderer& r,const glm::mat4& root) {
    return moved(root,-108,r.heights.at(-108,36)+.15f,36);
}
