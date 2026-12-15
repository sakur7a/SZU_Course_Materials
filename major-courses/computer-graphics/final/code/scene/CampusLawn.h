#pragma once
// 在已贴地的草坪内采样并按相机距离显示草叶。
std::vector<Vertex> makeLawnBlades(const std::vector<Vertex>& lawn) {
    // 只在已建模的草坪三角形内采样，草叶根部沿用同一块草坪的高程。
    std::vector<Vertex> blades;
    std::uint32_t seed = 41693u;
    const auto sample = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.0f;
    };
    for (size_t i=0; i+2<lawn.size(); i+=3) {
        const glm::vec3 a=lawn[i].p,b=lawn[i+1].p,c=lawn[i+2].p;
        const glm::vec3 plane=glm::cross(b-a,c-a);
        const float doubleArea=std::abs(plane.y);
        const glm::vec3 edges(glm::length(c-b),glm::length(a-c),glm::length(b-a));
        const float perimeter=edges.x+edges.y+edges.z;
        // 向内留出叶尖的最大偏移，避免穿过路缘或铺装。
        if (doubleArea<.14f*perimeter) continue;
        const auto followSlope=[&plane](glm::vec3 delta) {
            delta.y=-(plane.x*delta.x+plane.z*delta.z)/plane.y;
            return delta;
        };
        const int count=static_cast<int>(14.0f*doubleArea+sample());
        const glm::vec3 inset=edges*(.105f/doubleArea);
        const float usable=1.0f-inset.x-inset.y-inset.z;
        for (int j=0; j<count; ++j) {
            const float radial=std::sqrt(sample()), along=sample();
            const glm::vec3 weights=inset+usable*glm::vec3(1-radial,radial*(1-along),radial*along);
            const glm::vec3 center=a*weights.x+b*weights.y+c*weights.z;
            const float tuftHeight=.035f+.040f*sample();
            const float tint=sample();
            for (int leaf=0; leaf<3; ++leaf) {
                const float heading=6.2831853f*sample();
                const glm::vec3 bend(std::cos(heading),0,std::sin(heading));
                const glm::vec3 width=followSlope(glm::vec3(-bend.z,0,bend.x)*(.009f+.006f*sample()));
                const glm::vec3 foot=center + followSlope(bend*(.060f*sample())) - glm::vec3(0,.012f,0);
                const glm::vec3 tip=foot + glm::vec3(0,tuftHeight*(.72f+.40f*sample()),0) + bend*.042f;
                const glm::vec3 normal=glm::normalize(glm::vec3(0,1,0)-bend*.35f);
                blades.push_back({foot-width,normal,{tint,0}});
                blades.push_back({foot+width,normal,{tint,0}});
                blades.push_back({tip,normal,{tint,1}});
            }
        }
    }
    return blades;
}

class LawnBlades {
    glm::vec3 low,high;
public:
    explicit LawnBlades(const std::vector<Vertex>& vertices)
        : low(std::numeric_limits<float>::max()),high(-std::numeric_limits<float>::max()),mesh(vertices) {
        for (const auto& v:vertices) {
            low=glm::min(low,v.p);
            high=glm::max(high,v.p);
        }
    }
    Mesh mesh;
    bool withinDrawDistance(const glm::vec3& eye) const {
        return mesh.count && glm::length(eye-glm::clamp(eye,low,high))<22.0f;
    }
};
