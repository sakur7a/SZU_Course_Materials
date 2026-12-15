// 校园资源编译器。只在构建机运行，场景端仍为 C++11。
// 以源文件为准重建压缩块，保留所有旧地形和独立建筑的原始顶点精度。
#include "../runtime/CampusArchive.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <thread>
#include <utility>

namespace fs = std::filesystem;
using namespace campus::pack;
namespace {

struct Job {
    fs::path source;
    Entry entry;
    Bytes chunk;
    uint32_t master=none;
    uint32_t alias=none;
};

Bytes read(const fs::path& path, size_t expected) {
    std::ifstream f(path,std::ios::binary);
    Bytes data(expected);
    if (!f || !f.read(reinterpret_cast<char*>(data.data()),expected) || f.peek()!=EOF)
        throw std::runtime_error("Cannot read " + path.u8string());
    return data;
}

template<typename T>
void append(Bytes& dest,const T& value) {
    const size_t old=dest.size();
    dest.resize(old+sizeof(value));
    std::memcpy(dest.data()+old,&value,sizeof(value));
}

// 不把浮点数转成低精度坐标。按 32 位字段交织的逆序变换回原文件。
Bytes columns(const Bytes& src,Transform format) {
    const unsigned fields=format==TriangleColumns?24:8;
    const size_t rows=(src.size()-8)/(fields*4);
    Bytes out(src.size());
    std::memcpy(out.data(),src.data(),8);
    for (unsigned c=0;c<fields;++c) {
        uint32_t previous=0;
        for (size_t row=0;row<rows;++row) {
            uint32_t x;
            std::memcpy(&x,src.data()+8+(row*fields+c)*4,4);
            uint32_t encoded=format==VertexDelta?x-previous:x;
            std::memcpy(out.data()+8+(c*rows+row)*4,&encoded,4);
            previous=x;
        }
    }
    return out;
}

// 同名铺装及地形通常只在入口附近增删了少数面。先查完整三角形，再延长连续段。
// 哈希只是候选索引，每个命中都经过精确比较，不会合并材质接缝和反向面。
struct TriangleIndex {
    Bytes base;
    std::unordered_map<uint64_t,uint32_t> index;
    explicit TriangleIndex(const Job& master) : base(read(master.source,master.entry.record.unpacked)) {
        index.reserve(base.size()/triangleBytes);
        for (uint32_t i=0;i<faces();++i) index.emplace(campusHash(at(i),triangleBytes),i);
    }
    size_t faces() const { return (base.size()-8)/triangleBytes; }
    const unsigned char* at(size_t i) const { return base.data()+8+i*triangleBytes; }
    Bytes differences(const Bytes& raw) const {
        Bytes result(raw.begin(),raw.begin()+8);
        const uint32_t total=uint32_t((raw.size()-8)/triangleBytes);
        uint32_t first=0,i=0;
        auto literals = [&]() {
            if (i==first) return;
            append(result,uint32_t(i-first));
            append(result,none);
            result.insert(result.end(),raw.begin()+8+first*triangleBytes,raw.begin()+8+i*triangleBytes);
        };
        while (i<total) {
            const auto* ptr=raw.data()+8+i*triangleBytes;
            auto it=index.find(campusHash(ptr,triangleBytes));
            if (it==index.end() || std::memcmp(ptr,at(it->second),triangleBytes)) { ++i; continue; }
            literals();
            uint32_t count=1;
            while (i+count<total && it->second+count<faces() &&
                   !std::memcmp(ptr+count*triangleBytes,at(it->second+count),triangleBytes)) ++count;
            append(result,count);
            append(result,it->second);
            i+=count;
            first=i;
        }
        literals();
        return result;
    }
};

void compress(Job& job,const std::vector<Job>& jobs,const Archive* old) {
    auto& entry=job.entry;
    auto& r=entry.record;
    const Bytes data=read(job.source,r.unpacked);
    r.hash=campusHash(data.data(),data.size());
    // 新增原本后，旧版独立存储的同名网格有机会改为差分。只有不依赖原本的项可直接复用。
    if (old && job.master==none) {
        const Entry* existing=old->find(entry.name);
        if (existing && existing->record.unpacked==r.unpacked && existing->record.hash==r.hash &&
            existing->record.reference==none) {
            const auto& e=existing->record;
            job.chunk.assign(old->compressed(e),old->compressed(e)+e.packed);
            r.packed=e.packed;
            r.stage=e.stage;
            r.transform=e.transform;
            return;
        }
    }

    auto tryFormat=[&](const Bytes& input, Transform transform) {
        if (input.size()>maxFile) return;
        Bytes packed(campusBound(input.size()));
        size_t n=campusEncode(packed.data(),packed.size(),input.data(),input.size(),6);
        if (!n) throw std::runtime_error("Compression failed: "+entry.name);
        if (job.chunk.empty() || n<job.chunk.size()) {
            job.chunk.assign(packed.begin(),packed.begin()+n);
            r.packed=uint32_t(n);
            r.stage=uint32_t(input.size());
            r.transform=transform;
            r.reference=transform==TriangleRuns?job.master:none;
        }
    };
    const bool mesh=data.size()>8 && (data.size()-8)%triangleBytes==0 &&
                    std::memcmp(data.data(),"SZM1",4)==0;
    if (mesh && job.master!=none) {
        const auto& parent=jobs[job.master];
        // 工作线程只访问原本的路径和大小，故打包任务之间不需要互相等待。
        const Bytes delta=TriangleIndex(parent).differences(data);
        if (delta.size()<data.size()/2) {
            tryFormat(delta,TriangleRuns);
            if (delta.size()<data.size()/12) return;
        }
    }
    tryFormat(data,Original);
    if (mesh && data.size()>=3500) {
        tryFormat(columns(data,VertexDelta),VertexDelta);
        tryFormat(columns(data,TriangleColumns),TriangleColumns);
        tryFormat(columns(data,VertexColumns),VertexColumns);
    }
}

std::vector<Job> sources(const fs::path& dir) {
    std::vector<Job> jobs;
    for (const auto& path:fs::recursive_directory_iterator(dir)) {
        if (!path.is_regular_file()) continue;
        if (path.file_size()>maxFile) throw std::runtime_error("Asset too large: "+path.path().u8string());
        Job job{};
        job.source=path.path();
        job.entry.name=job.source.lexically_relative(dir).generic_u8string();
        auto& r=job.entry.record;
        r.nameBytes=uint32_t(job.entry.name.size());
        r.unpacked=uint32_t(path.file_size());
        r.reference=none;
        jobs.emplace_back(std::move(job));
    }
    // 根目录的原始地形在各个局部修改层之前，包内索引与系统目录遍历顺序无关。
    std::sort(jobs.begin(),jobs.end(),[](const Job& a,const Job& b) {
        const bool rootA=a.entry.name.find('/')==std::string::npos;
        const bool rootB=b.entry.name.find('/')==std::string::npos;
        return rootA==rootB ? a.entry.name<b.entry.name : rootA;
    });
    std::map<std::string,uint32_t> masters;
    for (uint32_t i=0;i<jobs.size();++i) {
        auto& item=jobs[i];
        if (item.source.extension()!=".mesh" || item.entry.record.unpacked<150000 ||
            (item.entry.record.unpacked-8)%triangleBytes!=0) continue;
        std::string name=item.source.filename().u8string();
        if (name.find("campus-")!=0) continue;
        auto pair=masters.emplace(name,i);
        if (!pair.second) item.master=pair.first->second;
    }
    if (jobs.empty()) throw std::runtime_error("No source assets found");
    return jobs;
}

void compare(const std::vector<Job>& jobs,const Archive& archive) {
    if (archive.list().size()!=jobs.size()) throw std::runtime_error("File count mismatch");
    Bytes restored;
    for (const auto& job:jobs) {
        const Entry* entry=archive.find(job.entry.name);
        if (!entry || entry->record.unpacked!=job.entry.record.unpacked)
            throw std::runtime_error("Missing or truncated entry: "+job.entry.name);
        restored.resize(entry->record.unpacked);
        archive.decode(*entry,restored.data());
        if (restored!=read(job.source,restored.size()))
            throw std::runtime_error("Resource mismatch: "+job.entry.name);
    }
    std::cout<<"Compared "<<jobs.size()<<" original files, all byte-identical.\n";
}

void save(std::vector<Job>& jobs,const fs::path& path) {
    Header h={"SZUPAK2",uint32_t(jobs.size()),0,0,0};
    std::map<std::pair<uint64_t,uint32_t>,uint32_t> byHash;
    Bytes directory;
    uint64_t sourceBytes=0, meshes=0, meshPacked=0;
    size_t shared=0,deltas=0;
    for (uint32_t i=0;i<jobs.size();++i) {
        Job& job=jobs[i];
        auto& entry=job.entry;
        auto& r=entry.record;
        sourceBytes+=r.unpacked;
        if (job.source.extension()==".mesh") meshes+=r.unpacked;
        const auto key=std::make_pair(r.hash,r.unpacked);
        auto pair=byHash.emplace(key,i);
        const Job& prior=jobs[pair.first->second];
        if (!pair.second && prior.entry.record.reference==none && prior.chunk==job.chunk &&
            prior.entry.record.transform==r.transform) {
            job.alias=pair.first->second;
            r.offset=prior.entry.record.offset;
            ++shared;
        } else {
            r.offset=h.dataBytes;
            h.dataBytes+=r.packed;
            if (job.source.extension()==".mesh") meshPacked+=r.packed;
        }
        if (r.reference!=none) ++deltas;
        append(directory,r);
        directory.insert(directory.end(),entry.name.begin(),entry.name.end());
    }
    h.directoryBytes=uint32_t(directory.size());
    h.directoryHash=campusHash(directory.data(),directory.size());
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(&h),sizeof(h));
    out.write(reinterpret_cast<const char*>(directory.data()),directory.size());
    for (const Job& job:jobs) if (job.alias==none)
        out.write(reinterpret_cast<const char*>(job.chunk.data()),job.chunk.size());
    out.close();
    std::cout<<"Campus pack: "<<jobs.size()<<" files, "<<shared<<" shared, "<<deltas<<" delta meshes. "
             <<sourceBytes<<" -> "<<fs::file_size(path)<<" bytes; mesh data "<<meshes<<" -> "<<meshPacked<<".\n";
}

// Ninja/CMake 已负责判断何时调用打包器。打包器内部只比较内容，
// 同秒、同大小的改动以及手工还原的旧时间戳也不会让模型失效。
int run(const fs::path& dir,const fs::path& dest,bool verify) {
    auto jobs=sources(dir);
    if (verify) { compare(jobs,Archive(dest.u8string())); return 0; }
    std::unique_ptr<Archive> old;
    if (fs::exists(dest)) {
        try {
            old.reset(new Archive(dest.u8string()));
            old->verify();
        } catch (const std::exception&) {
            old.reset();
            std::cout<<"Rebuilding invalid old archive.\n";
        }
    }
    std::atomic<size_t> next{0};
    const unsigned count=std::max(1u,std::min(8u,std::thread::hardware_concurrency()));
    std::vector<std::future<void>> workers;
    for (unsigned t=0;t<count;++t) workers.push_back(std::async(std::launch::async,[&] {
        for (size_t i=next++;i<jobs.size();i=next++) compress(jobs[i],jobs,old.get());
    }));
    for (auto& worker:workers) worker.get();
    // 只有索引、变换及每个压缩块都相同才复用整个文件，避免不必要的写盘。
    if (old && jobs.size()==old->list().size()) {
        bool equal=true;
        for (size_t i=0;i<jobs.size();++i) {
            const auto& job=jobs[i];
            const auto& stored=old->list()[i];
            const auto& a=job.entry.record;
            const auto& b=stored.record;
            if (stored.name!=job.entry.name || a.hash!=b.hash || a.unpacked!=b.unpacked ||
                a.packed!=b.packed || a.transform!=b.transform || a.reference!=b.reference ||
                a.stage!=b.stage || std::memcmp(job.chunk.data(),old->compressed(b),a.packed)) {
                equal=false;
                break;
            }
        }
        if (equal) return 0;
    }
    old.reset();
    if (!dest.parent_path().empty()) fs::create_directories(dest.parent_path());
    fs::path tmp=dest;
    tmp+=".tmp";
    save(jobs,tmp);
    try {
        // 校验后才替换可运行的旧包，失败或中断不会发布半份资源。
        Archive(tmp.u8string()).verify();
        fs::rename(tmp,dest);
    } catch (...) {
        fs::remove(tmp);
        throw;
    }
    return 0;
}
} // namespace

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) {
#else
int main(int argc,char** argv) {
#endif
    try {
        if ((argc!=3 && argc!=4) || (argc==4 && fs::path(argv[3])!="--verify"))
            throw std::runtime_error("Usage: campus-pack <source-assets> <archive> [--verify]");
        return run(argv[1],argv[2],argc==4);
    } catch (const std::exception& e) {
        std::cerr<<"Campus pack failed: "<<e.what()<<'\n';
        return 1;
    }
}
