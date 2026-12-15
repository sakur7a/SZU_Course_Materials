#pragma once

// 一个建筑一项任务。先在后台解析层级、检验材质、合并静态面，主线程再按原顺序上传。
// 每个任务只写自己的槽位，不依赖工作线程的完成顺序。
class CampusBuildings {
    std::vector<CampusAsset*> order;
    template<class Loader>
    void scheduleOne(campus::LoadingQueue& queue,std::unique_ptr<CampusAsset>& target,Loader load) {
        const size_t index=order.size();
        order.push_back(nullptr);
        queue.add([this,&target,load,index] {
            auto asset=load();
            if (asset) asset->prepare();
            order[index]=asset.get();
            target=std::move(asset);
        });
    }
public:
    std::unique_ptr<CampusAsset> lideAsset,litianAsset,lishanAsset,experimentalCanteenAsset;
    std::unique_ptr<CampusAsset> yujuanAsset,penglaiAsset,fenghuaiYinhuaAsset;
    std::array<std::unique_ptr<CampusAsset>,newZhaiIds.size()> newZhaiAssets;
    std::unique_ptr<CampusAsset> benyuanAsset;
    std::unique_ptr<CampusAsset> lingxiaoAsset;
    std::unique_ptr<CampusAsset> milanAsset;
    std::unique_ptr<CampusAsset> internationalAsset,huiguangAsset,huizhenAsset,huiyuanAsset,huidianAsset,huiziAsset,huizhiAsset,huiyunAsset;
    std::unique_ptr<CampusAsset> stonePlazaAsset,nanqiuAsset,taoliAsset,huixingAsset,yanhuiAsset,kaifengAsset,
                                 qiaoyuanOneAsset,qiaoyuanTwoAsset,xiyuanAsset,alumniAsset,yuanpingAsset,beixiaAsset,zhirouAsset,huiyanAsset,golfAsset,stadiumAsset,archiveAsset,huiwenAsset,huideAsset,huiyuAsset,huicuiAsset,huiyiAsset,wuyuzhangAsset;
    std::vector<std::unique_ptr<CampusAsset>> southCampusAssets;

    void schedule(campus::LoadingQueue& queue) {
        scheduleOne(queue,lideAsset,[]{ return CampusAsset::loadOptional("assets/modeling/lide-gate"); });
        scheduleOne(queue,litianAsset,[]{ return litianInstalled() ? CampusAsset::loadOptional("assets/modeling/litian-canteen") : nullptr; });
        scheduleOne(queue,lishanAsset,[]{ return loadInstalledCampusAsset(eastCanteensInstalled(),eastCanteenRuntime,"lishan-canteen"); });
        scheduleOne(queue,experimentalCanteenAsset,[]{ return loadInstalledCampusAsset(eastCanteensInstalled(),eastCanteenRuntime,"experimental-canteen"); });
        scheduleOne(queue,yujuanAsset,[]{ return loadInstalledCampusAsset(eastDormsInstalled(),eastDormRuntime,"yujuan-dormitory"); });
        scheduleOne(queue,penglaiAsset,[]{ return loadInstalledCampusAsset(eastDormsInstalled(),eastDormRuntime,"penglai-hostel"); });
        scheduleOne(queue,fenghuaiYinhuaAsset,[]{ return loadInstalledCampusAsset(eastDormsInstalled(),eastDormRuntime,"fenghuai-yinhua"); });
        scheduleOne(queue,benyuanAsset,[]{ return loadInstalledCampusAsset(benyuanInstalled(),benyuanRuntime,"benyuan-building"); });
        scheduleOne(queue,lingxiaoAsset,[]{ return loadInstalledCampusAsset(lingxiaoInstalled(),lingxiaoRuntime,"lingxiao-dormitory"); });
        scheduleOne(queue,milanAsset,[]{ return loadInstalledCampusAsset(milanInstalled(),milanRuntime,"milan-dormitory"); });
        scheduleOne(queue,internationalAsset,[]{ return loadInstalledCampusAsset(internationalInstalled(),internationalRuntime,"international-dormitory"); });
        scheduleOne(queue,huiguangAsset,[]{ return loadInstalledCampusAsset(huiguangInstalled(),huiguangRuntime,"huiguang-building"); });
        scheduleOne(queue,huizhenAsset,[]{ return loadInstalledCampusAsset(huizhenInstalled(),huizhenRuntime,"huizhen-building"); });
        scheduleOne(queue,huiyuanAsset,[]{ return loadInstalledCampusAsset(huiyuanInstalled(),huiyuanRuntime,"huiyuan-building"); });
        scheduleOne(queue,huidianAsset,[]{ return loadInstalledCampusAsset(huidianInstalled(),huidianRuntime,"huidian-library"); });
        scheduleOne(queue,huiziAsset,[]{ return loadInstalledCampusAsset(huiziInstalled(),huiziRuntime,"huizi-building"); });
        scheduleOne(queue,huizhiAsset,[]{ return loadInstalledCampusAsset(huizhiInstalled(),huizhiRuntime,"huizhi-library"); });
        scheduleOne(queue,huiyunAsset,[]{ return loadInstalledCampusAsset(huiyunInstalled(),huiyunRuntime,"huiyun-building"); });
        scheduleOne(queue,stonePlazaAsset,[]{ return loadInstalledCampusAsset(stonePlazaInstalled(),stonePlazaRuntime,"stone-plaza"); });
        scheduleOne(queue,nanqiuAsset,[]{ return loadInstalledCampusAsset(nanqiuInstalled(),nanqiuRuntime,"nanqiu-pool"); });
        scheduleOne(queue,taoliAsset,[]{ return loadInstalledCampusAsset(taoliInstalled(),taoliRuntime,"taoli-dormitory"); });
        scheduleOne(queue,huixingAsset,[]{ return loadInstalledCampusAsset(huixingInstalled(),huixingRuntime,"huixing-building"); });
        scheduleOne(queue,yanhuiAsset,[]{ return loadInstalledCampusAsset(yanhuiInstalled(),yanhuiRuntime,"yanhui-center"); });
        scheduleOne(queue,kaifengAsset,[]{ return loadKaifengAsset(); });
        scheduleOne(queue,qiaoyuanOneAsset,[]{ return loadInstalledCampusAsset(qiaoyuanOneInstalled(),qiaoyuanOneRuntime,"qiaoyuan-phase-one"); });
        scheduleOne(queue,qiaoyuanTwoAsset,[]{ return loadInstalledCampusAsset(qiaoyuanTwoInstalled(),qiaoyuanTwoRuntime,"qiaoyuan-phase-two"); });
        scheduleOne(queue,xiyuanAsset,[]{ return loadInstalledCampusAsset(xiyuanInstalled(),xiyuanRuntime,"xiyuan-galleries"); });
        scheduleOne(queue,alumniAsset,[]{ return loadInstalledCampusAsset(alumniInstalled(),alumniRuntime,"alumni-square"); });
        scheduleOne(queue,yuanpingAsset,[]{ return loadInstalledCampusAsset(yuanpingInstalled(),yuanpingRuntime,"yuanping-gymnasium"); });
        scheduleOne(queue,beixiaAsset,[]{ return loadInstalledCampusAsset(beixiaInstalled(),beixiaRuntime,"beixia-pool"); });
        scheduleOne(queue,zhirouAsset,[]{ return loadInstalledCampusAsset(zhirouInstalled(),zhirouRuntime,"zhirou-gymnasium"); });
        scheduleOne(queue,huiyanAsset,[]{ return loadInstalledCampusAsset(huiyanInstalled(),huiyanRuntime,"huiyan-building"); });
        scheduleOne(queue,golfAsset,[]{ return loadInstalledCampusAsset(golfInstalled(),golfRuntime,"golf-practice-pavilion"); });
        scheduleOne(queue,stadiumAsset,[]{ return loadInstalledCampusAsset(stadiumInstalled(),stadiumRuntime,"yuehai-stadium"); });
        scheduleOne(queue,archiveAsset,[]{ return loadInstalledCampusAsset(archiveInstalled(),archiveRuntime,"archive-building"); });
        scheduleOne(queue,huiwenAsset,[]{ return loadInstalledCampusAsset(huiwenInstalled(),huiwenRuntime,"huiwen-complex"); });
        scheduleOne(queue,huideAsset,[]{ return loadInstalledCampusAsset(huideInstalled(),huideRuntime,"huide-complex"); });
        scheduleOne(queue,huiyuAsset,[]{ return loadInstalledCampusAsset(huiyuInstalled(),huiyuRuntime,"huiyu-building"); });
        scheduleOne(queue,huicuiAsset,[]{ return loadInstalledCampusAsset(huicuiInstalled(),huicuiRuntime,"huicui-building"); });
        scheduleOne(queue,huiyiAsset,[]{ return loadInstalledCampusAsset(huiyiInstalled(),huiyiRuntime,"huiyi-complex"); });
        scheduleOne(queue,wuyuzhangAsset,[]{ return loadInstalledCampusAsset(wuyuzhangInstalled(),wuyuzhangRuntime,"wuyuzhang-building"); });
        if (southCampusInstalled()) {
            southCampusAssets.resize(sizeof(southCampusIds)/sizeof(*southCampusIds));
            for (size_t i=0;i<southCampusAssets.size();++i)
                scheduleOne(queue,southCampusAssets[i],[i]{
                    auto asset=loadInstalledCampusAsset(true,southCampusRuntime,southCampusIds[i]);
                    if(asset && std::string(southCampusIds[i])=="zhili-complex"){
                        campus::Input data(zhili::directory+"storey.tsv");
                        float floor,soffit,rise;
                        if(!(data>>floor>>soffit>>rise))throw std::runtime_error("Invalid Zhili floor levels");
                        asset->raiseUpperWing("L2_suspended_glass_block",floor,soffit,rise);
                    }
                    return asset;
                });
        }
        if (newZhaiInstalled()) {
            for (size_t i=0;i<newZhaiIds.size();++i)
                scheduleOne(queue,newZhaiAssets[i],[i]{
                    return loadInstalledCampusAsset(true,newZhaiRuntime,newZhaiIds[i]);
                });
        }
    }
    void upload(BuildingTextures& textures) {
        for (auto* asset:order) if (asset) asset->upload(textures);
        if (glGetError()!=GL_NO_ERROR) throw std::runtime_error("Building upload failed");
    }
};
