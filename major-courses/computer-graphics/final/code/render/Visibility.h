#pragma once
// 按当前绘制通道的视锥和水线裁剪模型。
// 每个通道各自的裁剪体。镜像和阴影不能依赖主相机的可见集。
struct DrawVolume {
    glm::mat4 clip{1.f};
    float waterline=-10000.f;
    bool enabled=false;
    void set(const glm::mat4& vp,float low=-10000.f){
        clip=vp;waterline=low;enabled=true;
    }
    bool intersects(const glm::vec3& low,const glm::vec3& high,const glm::mat4& model) const{
        if(!enabled)return true;
        const glm::vec3 center=(low+high)*.5f,half=(high-low)*.5f;
        const glm::vec4 world=model*glm::vec4(center,1);
        const glm::vec3 y(model[0].y,model[1].y,model[2].y);
        if(world.y+glm::dot(half,glm::abs(y))<waterline-.025f)return false;
        const glm::mat4 rows=glm::transpose(clip*model);
        // 支撑点法：一整个包围盒在同一裁剪面之外才跳过绘制。
        for(int j=0;j<6;++j){
            const glm::vec4 p=rows[3]+rows[j/2]*(j%2?-1.f:1.f);
            if(glm::dot(p,glm::vec4(center,1))+glm::dot(glm::abs(glm::vec3(p)),half)<-.012f)return false;
        }
        return true;
    }
};
DrawVolume visibleVolume;
