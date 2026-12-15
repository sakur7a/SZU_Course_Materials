#pragma once
#include "CampusCodec.h"
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <stdexcept>

namespace campus {
namespace pack {

// 小端 SZP2。索引中保存相对 assets 的 UTF-8 名称，每个文件可独立解压。
// 全等文件共享一个区间。差分最多引用一份原本，禁止递归链。
const uint32_t none = 0xffffffffu;
const uint32_t maxFile = 256u << 20;
const uint32_t triangleBytes = 3 * 8 * 4;
enum Transform : uint32_t { Original, VertexColumns, TriangleColumns, VertexDelta, TriangleRuns };

struct Header {
    char magic[8];
    uint32_t count, directoryBytes;
    uint64_t dataBytes, directoryHash;
};

struct Record {
    uint64_t offset, hash;
    uint32_t packed, unpacked, stage, transform, reference, nameBytes;
};
static_assert(sizeof(Header)==32 && sizeof(Record)==40, "SZP2 requires fixed width fields");

struct Entry {
    Record record;
    std::string name;
};

using Bytes = std::vector<unsigned char>;
void restoreColumns(void* output, const void* columns, size_t size, Transform type);

// 内存映射仅为只读。压缩数据和目录不可变，工作线程各自解码到独立缓冲。
class Archive {
    struct File;
    std::unique_ptr<File> file;
    std::unordered_map<std::string, uint32_t> lookup;
    std::vector<Entry> entries;
    const unsigned char* payload = nullptr;
public:
    explicit Archive(const std::string& filename);
    ~Archive();
    const Entry* find(const std::string& name) const;
    const std::vector<Entry>& list() const { return entries; }
    const unsigned char* compressed(const Record& r) const { return payload + r.offset; }
    void decode(const Entry& entry, void* output) const;
    void verify() const;
};

} // pack
} // campus
