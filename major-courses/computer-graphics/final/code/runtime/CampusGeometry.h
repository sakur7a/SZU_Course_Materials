#pragma once
#include <glm/glm.hpp>
#include <cstdint>
#include <string>
#include <vector>

// SZM1 与 GPU 共用布局。顶点的八个标量都参与去重，不合并硬边、UV 接缝或窗灯编码。
struct Vertex { glm::vec3 p,n; glm::vec2 uv; };
static_assert(sizeof(Vertex)==8*sizeof(float),"Unexpected packed mesh vertex layout");

namespace campus {
std::vector<Vertex> readVertices(const std::string& path, bool allowEmpty);

struct Bounds {
    glm::vec3 low{0},high{0};
    void measure(const std::vector<Vertex>& vertices);
};

struct PreparedMesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> large;
    std::vector<uint16_t> small;
    Bounds bounds;
    explicit PreparedMesh(std::vector<Vertex>&& input);
    size_t count() const {
        return !small.empty()?small.size():!large.empty()?large.size():vertices.size();
    }
};
} // campus
