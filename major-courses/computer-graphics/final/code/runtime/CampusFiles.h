#pragma once
#include "CampusArchive.h"
#include <fstream>
#include <functional>
#include <streambuf>
#include <future>

namespace campus {

// 正式版只读包。没有安装包时继续支持独立建模探测用的 assets/ 散件。
const pack::Archive* archive();
bool exists(const std::string& path);
bool directory(const std::string& path);

struct Data {
    explicit Data(size_t n):bytes(new unsigned char[n?n:1]),size(n) {}
    std::unique_ptr<unsigned char[]> bytes;
    size_t size;
};
using DataRef = std::shared_ptr<const Data>;
DataRef openData(const std::string& path);

// 文本索引、路线、地形沿用标准流提取操作，避免把每个文件再复制到 stringstream。
class Input final : public std::istream {
    class Buffer : public std::streambuf {
        pos_type seekoff(off_type n,std::ios::seekdir dir,std::ios::openmode mode) override;
        pos_type seekpos(pos_type pos,std::ios::openmode mode) override;
    public:
        void bind(const Data& data,bool atEnd);
    } memory;
    DataRef bytes;
    std::filebuf disk;
public:
    explicit Input(const std::string& path,std::ios::openmode mode=std::ios::in);
};

// 所有 CPU 工作在加载期间收束，任务成功后再把所有权交回 OpenGL 线程。
class LoadingQueue {
    std::vector<std::function<void()>> jobs;
    std::vector<std::future<void>> workers;
    struct State;
    std::unique_ptr<State> state;
public:
    LoadingQueue();
    ~LoadingQueue();
    void add(std::function<void()> task);
    void start(bool (*onStartup)(const std::string&,size_t));
    void wait(const std::function<void()>& poll={});
    void release();
    LoadingQueue(const LoadingQueue&)=delete;
    LoadingQueue& operator=(const LoadingQueue&)=delete;
};

} // campus
