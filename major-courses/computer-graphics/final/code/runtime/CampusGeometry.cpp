#include "CampusGeometry.h"
#include "CampusFiles.h"
#include <cstring>

namespace campus {

std::vector<Vertex> readVertices(const std::string& path,bool allowEmpty) {
    auto data=openData(path);
    auto src=data->bytes.get();
    if (data->size<8 || std::memcmp(src,"SZM1",4)!=0)
        throw std::runtime_error("Invalid mesh header: "+path);
    uint32_t count=0;
    std::memcpy(&count,src+4,4);
    if ((!allowEmpty && !count) || count>500000 || count%3 ||
        data->size!=8+sizeof(Vertex)*size_t(count))
        throw std::runtime_error("Invalid triangle stream: "+path);
    std::vector<Vertex> vertices(count);
    if (count) std::memcpy(vertices.data(),src+8,count*sizeof(Vertex));
    return vertices;
}

void Bounds::measure(const std::vector<Vertex>& vertices) {
    if (vertices.empty()) return;
    low=high=vertices.front().p;
    for (const auto& vertex:vertices) {
        low=glm::min(low,vertex.p);
        high=glm::max(high,vertex.p);
    }
}

PreparedMesh::PreparedMesh(std::vector<Vertex>&& input) {
    // 线性探测只用一张连续索引表。首次出现的顶点决定编号，面片及绘制次序保持原样。
    size_t capacity=16;
    while (capacity<input.size()*3/2) capacity*=2;
    std::vector<uint32_t> slots(capacity,UINT32_MAX);
    vertices.reserve(input.size());
    large.reserve(input.size());
    for (const auto& v:input) {
        size_t pos=campusHash(&v,sizeof(Vertex))&(capacity-1);
        while (slots[pos]!=UINT32_MAX && std::memcmp(&vertices[slots[pos]],&v,sizeof(Vertex))!=0)
            pos=(pos+1)&(capacity-1);
        if (slots[pos]==UINT32_MAX) {
            slots[pos]=uint32_t(vertices.size());
            vertices.push_back(v);
        }
        large.push_back(slots[pos]);
    }
    const bool narrow=vertices.size()<=65535;
    size_t indexed=vertices.size()*sizeof(Vertex)+large.size()*(narrow?2:4);
    if (indexed>=input.size()*sizeof(Vertex)) {
        vertices=std::move(input);
        large.clear();
    } else if (narrow) {
        small.assign(large.begin(),large.end());
        std::vector<uint32_t>().swap(large);
    }
    bounds.measure(vertices);
}
} // campus
