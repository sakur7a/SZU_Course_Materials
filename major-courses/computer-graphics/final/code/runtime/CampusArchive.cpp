#include "CampusArchive.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace campus {
namespace pack {

struct Archive::File {
    const unsigned char* bytes = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    explicit File(const std::string& filename) {
        // 程序使用相对路径 assets/campus.szp。构建工具传入 UTF-8 路径。
        const int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, filename.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> path(len);
        if (!len || !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, filename.c_str(), -1, path.data(), len))
            throw std::runtime_error("Invalid pack path");
        HANDLE h = CreateFileW(path.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h==INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open " + filename);
        LARGE_INTEGER stat{};
        if (GetFileSizeEx(h,&stat) && stat.QuadPart>0) size = uint64_t(stat.QuadPart);
        HANDLE mapping = CreateFileMappingW(h,nullptr,PAGE_READONLY,0,0,nullptr);
        CloseHandle(h);
        if (!mapping) throw std::runtime_error("Cannot map " + filename);
        bytes = static_cast<const unsigned char*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,0));
        CloseHandle(mapping);
        if (!bytes) throw std::runtime_error("Cannot view " + filename);
    }
    ~File() { if (bytes) UnmapViewOfFile(bytes); }
#else
    Bytes storage;
    explicit File(const std::string& filename) {
        std::ifstream f(filename,std::ios::binary|std::ios::ate);
        if (!f || f.tellg()<=0) throw std::runtime_error("Cannot open " + filename);
        size = uint64_t(f.tellg());
        storage.resize(size);
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(storage.data()),size)) throw std::runtime_error("Truncated " + filename);
        bytes = storage.data();
    }
#endif
};

static void check(bool valid,const std::string& where) {
    if (!valid) throw std::runtime_error("Invalid campus pack: " + where);
}

Archive::Archive(const std::string& filename) : file(new File(filename)) {
    Header header;
    check(file->size>=sizeof(header),filename);
    std::memcpy(&header,file->bytes,sizeof(header));
    const unsigned char* at = file->bytes + sizeof(header);
    const uint64_t remaining = file->size-sizeof(header);
    check(std::memcmp(header.magic,"SZUPAK2",8)==0 && header.count>0 && header.count<500000 &&
          header.directoryBytes<=remaining && header.dataBytes==remaining-header.directoryBytes &&
          header.directoryBytes<=64*1024*1024 &&
          campusHash(at,header.directoryBytes)==header.directoryHash, "directory");
    payload=at+header.directoryBytes;
    entries.reserve(header.count);
    lookup.reserve(header.count*2);
    for (uint32_t i=0;i<header.count;++i) {
        Entry e{};
        auto& r=e.record;
        check(size_t(payload-at)>=sizeof(Record),"truncated entry");
        std::memcpy(&r,at,sizeof(Record)); at+=sizeof(Record);
        check(r.nameBytes && r.nameBytes<=4096 && r.nameBytes<=size_t(payload-at),"entry path");
        e.name.assign(reinterpret_cast<const char*>(at),r.nameBytes);
        at+=r.nameBytes;
        check(e.name[0]!='/' && e.name.find("..")==std::string::npos &&
              e.name.find_first_of("\\:")==std::string::npos && e.name.find('\0')==std::string::npos &&
              lookup.emplace(e.name,i).second,e.name);
        check(r.offset<=header.dataBytes && r.packed && r.packed<=header.dataBytes-r.offset &&
              r.unpacked<=maxFile && r.stage<=maxFile && r.transform<=TriangleRuns, e.name);
        if (r.transform!=Original) {
            check(r.unpacked>=8 && (r.unpacked-8)%triangleBytes==0, e.name);
        }
        if (r.transform==TriangleRuns) {
            check(r.reference<i && entries[r.reference].record.transform!=TriangleRuns &&
                  entries[r.reference].record.unpacked>=8 && r.stage>=8,e.name);
        } else {
            check(r.reference==none && r.stage==r.unpacked,e.name);
        }
        entries.emplace_back(std::move(e));
    }
    check(at==payload,"trailing directory bytes");
}

Archive::~Archive() = default;

const Entry* Archive::find(const std::string& name) const {
    const auto item=lookup.find(name);
    return item==lookup.end()?nullptr:&entries[item->second];
}

// SZM1 中同属性分列存储。使用无符号整数作差，浮点位模式（包括 -0）原样保留。
template<unsigned columns, bool delta>
static void interleave(unsigned char* dst,const unsigned char* src,size_t count) {
    uint32_t accum[columns]={};
    for (size_t row=0;row<count;++row) {
        for (unsigned c=0;c<columns;++c) {
            uint32_t value;
            std::memcpy(&value,src+4*(c*count+row),4);
            if (delta) value=accum[c]+=value;
            std::memcpy(dst+4*(row*columns+c),&value,4);
        }
    }
}

void restoreColumns(void* output,const void* columns,size_t size,Transform type) {
    std::memcpy(output,columns,8);
    auto dst=static_cast<unsigned char*>(output)+8;
    auto src=static_cast<const unsigned char*>(columns)+8;
    if (type==VertexDelta) interleave<8,true>(dst,src,(size-8)/32);
    else if (type==VertexColumns) interleave<8,false>(dst,src,(size-8)/32);
    else interleave<24,false>(dst,src,(size-8)/triangleBytes);
}

// 每段给出三角面数量和原本的起始面号。新面用 none 标记并紧跟完整顶点。
static void restoreRuns(unsigned char* output,size_t bytes,const unsigned char* data,size_t stage,
                        const Bytes& base,const std::string& name) {
    std::memcpy(output,data,8);
    size_t out=8,at=8;
    while (out<bytes) {
        check(stage-at>=8,name);
        uint32_t count,index;
        std::memcpy(&count,data+at,4);
        std::memcpy(&index,data+at+4,4);
        at+=8;
        check(count && count<=(bytes-out)/triangleBytes,name);
        const size_t n=size_t(count)*triangleBytes;
        if (index==none) {
            check(n<=stage-at,name);
            std::memcpy(output+out,data+at,n);
            at+=n;
        } else {
            const size_t faces=(base.size()-8)/triangleBytes;
            check(index<=faces && count<=faces-index,name);
            std::memcpy(output+out,base.data()+8+size_t(index)*triangleBytes,n);
        }
        out+=n;
    }
    check(at==stage,name);
}

void Archive::decode(const Entry& e,void* output) const {
    const auto& r=e.record;
    std::unique_ptr<unsigned char[]> scratch;
    if (r.transform!=Original) scratch.reset(new unsigned char[r.stage]);
    check(campusDecode(scratch?scratch.get():output,r.stage,compressed(r),r.packed)!=0,e.name);
    if (r.transform==TriangleRuns) {
        const Entry& parent=entries[r.reference];
        Bytes base(parent.record.unpacked);
        decode(parent,base.data());
        restoreRuns(static_cast<unsigned char*>(output),r.unpacked,scratch.get(),r.stage,base,e.name);
    } else if (r.transform!=Original) {
        restoreColumns(output,scratch.get(),r.unpacked,Transform(r.transform));
    }
    check(campusHash(output,r.unpacked)==r.hash,e.name);
}

void Archive::verify() const {
    uint64_t raw=0;
    Bytes bytes;
    for (const auto& e:entries) {
        bytes.resize(e.record.unpacked);
        decode(e,bytes.data());
        raw+=bytes.size();
    }
    std::cout << "Campus pack verified: " << entries.size() << " entries, " << raw << " bytes restored from "
              << file->size << " bytes.\n";
}

} // pack
} // campus
