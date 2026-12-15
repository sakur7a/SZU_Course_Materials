#pragma once
// 每个命令只登记一次。命令行、--list-checks 与自动验收共用这个目录。
// 对同一次启动收到的多项检查，仍按既有次序执行最先匹配的一项。
namespace checks {
struct Options {
    bool hasAssetAngle=false;
    float assetAngle=0;
    bool kaifengOpen=false;
};
struct Command {
    const char* name;
    std::function<int()> run;
};

inline Command walk(const char* option,bool (*installed)(),const char* folder,const char* file,
                    size_t routes,int mode,const char* missing) {
    return {option,[=] {
        if (installed && !installed()) throw std::runtime_error(missing);
        return verifyEntryWalk((std::string(folder)+file).c_str(),routes,mode);
    }};
}
inline Command model(const char* option,bool (*installed)(),const char* folder,const char* id,
                     bool open,const char* missing) {
    return {option,[=] {
        auto asset=loadInstalledCampusAsset(installed(),folder,id);
        if (!asset) throw std::runtime_error(missing);
        std::cout<<asset->report(open?asset->maximumAngle():0.f)<<"\n";
        return 0;
    }};
}

inline std::vector<Command> catalog(const Options& options) {
    return {
        {"--pack-check",[] {
            if (!campus::archive()) throw std::runtime_error("No campus pack installed");
            campus::archive()->verify();
            return 0;
        }},
        {"--motion-check",[] { return checkLocomotion(); }},
        {"--avatar-walk-check",[] { return verifyAvatarWalk(); }},
        {"--yuanping-walk-check",[] {
            return verifyEntryWalk(yuanpingInstalled() ? (std::string(yuanpingRuntime)+"entry-routes.tsv").c_str()
                                                       : "assets/campus-yuanping-entry-routes.tsv",5,false);
        }},
        model("--yuanping-asset-check",yuanpingInstalled,yuanpingRuntime,"yuanping-gymnasium",false,"Yuanping package is missing"),
        {"--stadium-walk-check",[] { return verifyEntryWalk("assets/campus-stadium-entry-routes.tsv",3,true); }},
        walk("--stadium-aisle-check",stadiumInstalled,stadiumRuntime,"aisle-routes.tsv",12,0,"Stadium package is missing"),
        model("--stadium-asset-check",stadiumInstalled,stadiumRuntime,"yuehai-stadium",false,"Stadium package is missing"),
        walk("--archive-walk-check",archiveInstalled,archiveRuntime,"walk-routes.tsv",3,0,"Archive package is missing"),
        model("--archive-asset-check",archiveInstalled,archiveRuntime,"archive-building",true,"Archive package is missing"),
        walk("--huiwen-walk-check",huiwenInstalled,huiwenRuntime,"walk-routes.tsv",3,0,"Huiwen package is missing"),
        model("--huiwen-asset-check",huiwenInstalled,huiwenRuntime,"huiwen-complex",false,"Huiwen package is missing"),
        walk("--huide-walk-check",huideInstalled,huideRuntime,"walk-routes.tsv",6,0,"Huide package is missing"),
        model("--huide-asset-check",huideInstalled,huideRuntime,"huide-complex",true,"Huide package is missing"),
        walk("--huiyu-walk-check",huiyuInstalled,huiyuRuntime,"walk-routes.tsv",3,0,"Huiyu package is missing"),
        model("--huiyu-asset-check",huiyuInstalled,huiyuRuntime,"huiyu-building",true,"Huiyu package is missing"),
        walk("--huicui-walk-check",huicuiInstalled,huicuiRuntime,"walk-routes.tsv",6,0,"Huicui package is missing"),
        walk("--zhicheng-road-check",zhichengRoadInstalled,zhichengRoadRuntime,"walk-routes.tsv",5,0,"Zhicheng road approach is missing"),
        walk("--road-crossing-walk-check",roadDetailInstalled,roadDetailRuntime,"walk-routes.tsv",3,0,"Road crossing assets are missing"),
        walk("--south-campus-walk-check",southCampusInstalled,southCampusRuntime,"walk-routes.tsv",15,0,"South campus assets are missing"),
        walk("--wuyuzhang-walk-check",wuyuzhangInstalled,wuyuzhangRuntime,"walk-routes.tsv",3,0,"Wu Yuzhang package is missing"),
        walk("--huiyi-walk-check",huiyiInstalled,huiyiRuntime,"walk-routes.tsv",12,0,"Huiyi package is missing"),
        model("--huicui-asset-check",huicuiInstalled,huicuiRuntime,"huicui-building",true,"Huicui package is missing"),
        walk("--beixia-walk-check",beixiaInstalled,beixiaRuntime,"walk-routes.tsv",9,0,"Beixia package is missing"),
        model("--beixia-asset-check",beixiaInstalled,beixiaRuntime,"beixia-pool",false,"Beixia package is missing"),
        walk("--zhirou-walk-check",zhirouInstalled,zhirouRuntime,"walk-routes.tsv",6,0,"Zhirou package is missing"),
        model("--zhirou-asset-check",zhirouInstalled,zhirouRuntime,"zhirou-gymnasium",false,"Zhirou package is missing"),
        walk("--huiyan-walk-check",huiyanInstalled,huiyanRuntime,"walk-routes.tsv",3,0,"Huiyan package is missing"),
        model("--huiyan-asset-check",huiyanInstalled,huiyanRuntime,"huiyan-building",false,"Huiyan package is missing"),
        walk("--golf-walk-check",golfInstalled,golfRuntime,"walk-routes.tsv",9,0,"Golf pavilion package is missing"),
        model("--golf-asset-check",golfInstalled,golfRuntime,"golf-practice-pavilion",true,"Golf pavilion package is missing"),
        {"--interior-roads-check",[] { return verifyEntryWalk("assets/modeling/interior-roads/routes.tsv",20,0); }},
        {"--landscape-walk-check",[] { return verifyEntryWalk("assets/modeling/landscape/routes.tsv",9,0); }},
        {"--north-library-walk-check",[] { return verifyEntryWalk("assets/campus-north-library-entry-routes.tsv",3,2); }},
        {"--north-library-upper-check",[] { return verifyEntryWalk("assets/campus-north-library-upper-routes.tsv",4,0); }},
        {"--huixing-walk-check",[] { return verifyEntryWalk("assets/campus-huixing-entry-routes.tsv",3,2); }},
        model("--huixing-asset-check",huixingInstalled,huixingRuntime,"huixing-building",false,"Huixing package is missing"),
        walk("--litian-walk-check",nullptr,litianRuntime,"entry-routes.tsv",5,0,nullptr),
        walk("--east-canteen-walk-check",nullptr,eastCanteenRuntime,"entry-routes.tsv",12,0,nullptr),
        {"--east-canteen-asset-check",[] {
            auto lishan = loadInstalledCampusAsset(eastCanteensInstalled(),eastCanteenRuntime,"lishan-canteen");
            auto experimental = loadInstalledCampusAsset(eastCanteensInstalled(),eastCanteenRuntime,"experimental-canteen");
            if (!lishan || !experimental) throw std::runtime_error("East canteen package is missing");
            std::cout << "{\"status\":\"passed\",\"lishan\":" << lishan->report(0.0f)
                      << ",\"experimental\":" << experimental->report(0.0f) << "}\n";
            return 0;
        }},
        walk("--east-dorm-walk-check",nullptr,eastDormRuntime,"entry-routes.tsv",12,0,nullptr),
        walk("--new-zhai-walk-check",newZhaiInstalled,newZhaiRuntime,"entry-routes.tsv",9,0,"New Zhai package is missing"),
        walk("--benyuan-walk-check",benyuanInstalled,benyuanRuntime,"entry-routes.tsv",6,0,"Benyuan package is missing"),
        model("--benyuan-asset-check",benyuanInstalled,benyuanRuntime,"benyuan-building",false,"Benyuan package is missing"),
        walk("--lingxiao-walk-check",lingxiaoInstalled,lingxiaoRuntime,"entry-routes.tsv",3,0,"Lingxiao package is missing"),
        model("--lingxiao-asset-check",lingxiaoInstalled,lingxiaoRuntime,"lingxiao-dormitory",false,"Lingxiao package is missing"),
        walk("--milan-walk-check",milanInstalled,milanRuntime,"entry-routes.tsv",3,0,"Milan package is missing"),
        model("--milan-asset-check",milanInstalled,milanRuntime,"milan-dormitory",false,"Milan package is missing"),
        walk("--international-walk-check",internationalInstalled,internationalRuntime,"entry-routes.tsv",3,0,"International dormitory package is missing"),
        model("--international-asset-check",internationalInstalled,internationalRuntime,"international-dormitory",false,"International dormitory package is missing"),
        walk("--huiguang-walk-check",huiguangInstalled,huiguangRuntime,"entry-routes.tsv",3,0,"Huiguang package is missing"),
        model("--huiguang-asset-check",huiguangInstalled,huiguangRuntime,"huiguang-building",false,"Huiguang package is missing"),
        walk("--huizhen-walk-check",huizhenInstalled,huizhenRuntime,"courtyard-routes.tsv",6,0,"Huizhen package is missing"),
        model("--huizhen-asset-check",huizhenInstalled,huizhenRuntime,"huizhen-building",false,"Huizhen package is missing"),
        walk("--huiyuan-walk-check",huiyuanInstalled,huiyuanRuntime,"walk-routes.tsv",6,0,"Huiyuan package is missing"),
        model("--huiyuan-asset-check",huiyuanInstalled,huiyuanRuntime,"huiyuan-building",false,"Huiyuan package is missing"),
        walk("--huidian-walk-check",huidianInstalled,huidianRuntime,"bridge-landings-routes.tsv",10,0,"Huidian package is missing"),
        model("--huidian-asset-check",huidianInstalled,huidianRuntime,"huidian-library",true,"Huidian package is missing"),
        walk("--huizi-walk-check",huiziInstalled,huiziRuntime,"walk-routes.tsv",12,0,"Huizi package is missing"),
        model("--huizi-asset-check",huiziInstalled,huiziRuntime,"huizi-building",false,"Huizi package is missing"),
        walk("--huizhi-walk-check",huizhiInstalled,huizhiRuntime,"walk-routes.tsv",8,0,"Huizhi package is missing"),
        model("--huizhi-asset-check",huizhiInstalled,huizhiRuntime,"huizhi-library",true,"Huizhi package is missing"),
        walk("--huiyun-walk-check",huiyunInstalled,huiyunRuntime,"walk-routes.tsv",12,0,"Huiyun package is missing"),
        model("--huiyun-asset-check",huiyunInstalled,huiyunRuntime,"huiyun-building",false,"Huiyun package is missing"),
        walk("--stone-plaza-walk-check",stonePlazaInstalled,stonePlazaRuntime,"walk-routes.tsv",9,0,"Stone Plaza package is missing"),
        model("--stone-plaza-asset-check",stonePlazaInstalled,stonePlazaRuntime,"stone-plaza",false,"Stone Plaza package is missing"),
        walk("--nanqiu-walk-check",nanqiuInstalled,nanqiuRuntime,"walk-routes.tsv",6,0,"Nanqiu package is missing"),
        model("--nanqiu-asset-check",nanqiuInstalled,nanqiuRuntime,"nanqiu-pool",false,"Nanqiu package is missing"),
        walk("--taoli-walk-check",taoliInstalled,taoliRuntime,"entry-routes.tsv",3,0,"Taoli package is missing"),
        model("--taoli-asset-check",taoliInstalled,taoliRuntime,"taoli-dormitory",false,"Taoli package is missing"),
        walk("--yanhui-walk-check",yanhuiInstalled,yanhuiRuntime,"walk-routes.tsv",5,0,"Yanhui package is missing"),
        model("--yanhui-asset-check",yanhuiInstalled,yanhuiRuntime,"yanhui-center",false,"Yanhui package is missing"),
        walk("--kaifeng-walk-check",kaifengInstalled,kaifengRuntime,"walk-routes.tsv",6,0,"Kai Feng package is missing"),
        {"--kaifeng-asset-check",[&options] {
            auto asset=loadKaifengAsset();
            if (!asset) throw std::runtime_error("Kai Feng package is missing");
            std::cout << asset->report(options.kaifengOpen ? asset->maximumAngle() : 0.0f) << "\n";
            return 0;
        }},
        walk("--qiaoyuan-one-walk-check",qiaoyuanOneInstalled,qiaoyuanOneRuntime,"walk-routes.tsv",9,0,"Qiaoyuan phase-one package is missing"),
        model("--qiaoyuan-one-asset-check",qiaoyuanOneInstalled,qiaoyuanOneRuntime,"qiaoyuan-phase-one",false,"Qiaoyuan phase-one package is missing"),
        walk("--qiaoyuan-two-walk-check",qiaoyuanTwoInstalled,qiaoyuanTwoRuntime,"walk-routes.tsv",12,0,"Qiaoyuan phase-two package is missing"),
        model("--qiaoyuan-two-asset-check",qiaoyuanTwoInstalled,qiaoyuanTwoRuntime,"qiaoyuan-phase-two",false,"Qiaoyuan phase-two package is missing"),
        walk("--xiyuan-walk-check",xiyuanInstalled,xiyuanRuntime,"walk-routes.tsv",23,0,"Xiyuan package is missing"),
        model("--xiyuan-asset-check",xiyuanInstalled,xiyuanRuntime,"xiyuan-galleries",false,"Xiyuan package is missing"),
        walk("--alumni-walk-check",alumniInstalled,alumniRuntime,"walk-routes.tsv",12,0,"Alumni Square package is missing"),
        model("--alumni-asset-check",alumniInstalled,alumniRuntime,"alumni-square",false,"Alumni Square package is missing"),
        {"--new-zhai-asset-check",[] {
            if (!newZhaiInstalled()) throw std::runtime_error("New Zhai package is missing");
            std::ostringstream report;
            report << "{\"status\":\"passed\",\"assets\":{";
            for (size_t i=0;i<newZhaiIds.size();++i) {
                const char* id=newZhaiIds[i];
                auto asset=loadInstalledCampusAsset(true,newZhaiRuntime,id);
                if (i) report << ',';
                report << '"' << id << "\":" << asset->report(0.0f);
            }
            std::cout << report.str() << "}}\n";
            return 0;
        }},
        {"--east-dorm-asset-check",[] {
            auto yujuan = loadInstalledCampusAsset(eastDormsInstalled(),eastDormRuntime,"yujuan-dormitory");
            auto penglai = loadInstalledCampusAsset(eastDormsInstalled(),eastDormRuntime,"penglai-hostel");
            auto paired = loadInstalledCampusAsset(eastDormsInstalled(),eastDormRuntime,"fenghuai-yinhua");
            if (!yujuan || !penglai || !paired) throw std::runtime_error("East dorm package is missing");
            std::cout << "{\"status\":\"passed\",\"yujuan\":" << yujuan->report(0.0f)
                      << ",\"penglai\":" << penglai->report(0.0f)
                      << ",\"fenghuai_yinhua\":" << paired->report(0.0f) << "}\n";
            return 0;
        }},
        {"--litian-asset-check",[] {
            auto asset=CampusAsset::loadOptional("assets/modeling/litian-canteen");
            if (!litianInstalled() || !asset) throw std::runtime_error("Litian package is missing");
            std::cout << asset->report(0.0f);
            return 0;
        }},
        {"--asset-check",[&options] {
            std::unique_ptr<CampusAsset> asset=CampusAsset::loadOptional("assets/modeling/lide-gate");
            if (!asset) {
                if (options.hasAssetAngle) throw std::runtime_error("--asset-angle requires the Lide asset package");
                std::cout << "{\"status\":\"absent\",\"present\":false}\n";
            } else {
                asset->validateAngle(options.assetAngle);
                std::cout << asset->report(options.assetAngle);
            }
            return 0;
        }},
        {"--zhili-check",[] { return checkZhiliEvening(); }},
        {"--wenshan-check",[] { return checkWenshanEvening(); }},
        {"--streets-check",[] { return checkStreetDetails(); }},
        {"--lighting-check",[] { return checkCampusLight(); }},
        {"--map-check",[] { return nav::checkMap(); }},
        {"--self-test",[] { return selfTest(); }},
    };
}
} // checks
