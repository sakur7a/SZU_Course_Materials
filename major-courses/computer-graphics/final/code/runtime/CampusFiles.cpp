#include "CampusFiles.h"
#include <atomic>
#include <mutex>
#include <algorithm>
#include <thread>
#include <chrono>
#include <iostream>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace campus {
namespace {
std::unique_ptr<pack::Archive> mount() {
    const char* name="assets/campus.szp";
    std::ifstream file(name,std::ios::binary);
    if (!file) return nullptr;
    return std::unique_ptr<pack::Archive>(new pack::Archive(name));
}

struct Slot {
    std::once_flag once;
    DataRef data;
    bool prefetch=false;
};

// 一个进程只有一套校园。启动和释放都在主线程完成，后台只读索引。
// 解析完材质与网格后释放解压副本，避免全场景原始数据常驻内存。
std::unique_ptr<Slot[]> cache;
bool consuming=false;
const pack::Entry* lookup(const std::string& path) {
    if (path.compare(0,7,"assets/")!=0) return nullptr;
    return archive()->find(path.substr(7));
}

DataRef decode(const pack::Entry& entry) {
    auto buffer=std::make_shared<Data>(entry.record.unpacked);
    archive()->decode(entry,buffer->bytes.get());
    return buffer;
}

DataRef fetch(const pack::Entry& entry) {
    if (!cache) return decode(entry);
    auto& slot=cache[&entry-archive()->list().data()];
    if (!slot.prefetch) return decode(entry);
    // wait() 已回收全部工作线程，此后只有创建 OpenGL 上下文的主线程会读取资源。
    // 将预读缓冲交给使用者，随最后一个视图及时释放，避免原始数据与显存副本叠加。
    if (consuming) {
        if (slot.data) return std::move(slot.data);
        return decode(entry);
    }
    std::call_once(slot.once,[&]{slot.data=decode(entry);});
    return slot.data;
}
} // namespace

const pack::Archive* archive() {
    static const auto mounted=mount();
    return mounted.get();
}

bool exists(const std::string& path) {
    return archive()?lookup(path)!=nullptr:std::ifstream(path,std::ios::binary).good();
}

bool directory(const std::string& path) {
    if (archive()) return exists(path+"/placement.tsv");
#ifdef _WIN32
    const DWORD flags=GetFileAttributesA(path.c_str());
    if (flags==INVALID_FILE_ATTRIBUTES) {
        DWORD code=GetLastError();
        if (code==ERROR_FILE_NOT_FOUND || code==ERROR_PATH_NOT_FOUND) return false;
        throw std::runtime_error("Cannot inspect campus asset directory "+path);
    }
    if (!(flags&FILE_ATTRIBUTE_DIRECTORY)) throw std::runtime_error("Not an asset directory: "+path);
#else
    struct stat info;
    if (stat(path.c_str(),&info)!=0) {
        if (errno==ENOENT || errno==ENOTDIR) return false;
        throw std::runtime_error("Cannot inspect campus asset directory "+path);
    }
    if (!S_ISDIR(info.st_mode)) throw std::runtime_error("Not an asset directory: "+path);
#endif
    return true;
}

DataRef openData(const std::string& path) {
    if (archive()) {
        const auto* e=lookup(path);
        if (!e) throw std::runtime_error("No campus asset: "+path);
        return fetch(*e);
    }
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if (!f || f.tellg()<0 || f.tellg()>std::streamoff(pack::maxFile))
        throw std::runtime_error("Cannot read "+path);
    auto data=std::make_shared<Data>(size_t(f.tellg()));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(data->bytes.get()),data->size))
        throw std::runtime_error("Incomplete campus asset "+path);
    return data;
}

void Input::Buffer::bind(const Data& data,bool atEnd) {
    auto begin=reinterpret_cast<char*>(data.bytes.get());
    auto end=begin+data.size;
    setg(begin,atEnd?end:begin,end);
}
std::streampos Input::Buffer::seekoff(off_type n,std::ios::seekdir dir,std::ios::openmode mode) {
    const auto size=egptr()-eback();
    const auto origin=dir==std::ios::beg?0:dir==std::ios::cur?gptr()-eback():size;
    if (!(mode&std::ios::in) || n< -origin || n>size-origin) return pos_type(-1);
    setg(eback(),eback()+origin+n,egptr());
    return pos_type(origin+n);
}
std::streampos Input::Buffer::seekpos(pos_type pos,std::ios::openmode mode) {
    return seekoff(off_type(pos),std::ios::beg,mode);
}

Input::Input(const std::string& path,std::ios::openmode mode):std::istream(nullptr) {
    if (archive()) {
        const auto* e=lookup(path);
        if (!e) return;
        bytes=fetch(*e);
        memory.bind(*bytes,(mode&std::ios::ate)!=0);
        rdbuf(&memory);
    } else if (disk.open(path.c_str(),mode|std::ios::in)) {
        rdbuf(&disk);
    }
}

struct LoadingQueue::State {
    std::atomic<size_t> next{0};
    using Clock=std::chrono::steady_clock;
    Clock::time_point begin,end;
    std::atomic<unsigned> remaining{0};
    bool started=false;
};

LoadingQueue::LoadingQueue():state(new State) {}
LoadingQueue::~LoadingQueue() {
    // 异常退出也先回收读取线程，不能让它们引用已析构的建筑。
    for (auto& worker:workers) if (worker.valid()) worker.wait();
    if (state->started) { cache.reset();consuming=false; }
}
void LoadingQueue::add(std::function<void()> job) {
    if (state->started) throw std::logic_error("Cannot enqueue after loading starts");
    jobs.emplace_back(std::move(job));
}

void LoadingQueue::start(bool (*onStartup)(const std::string&,size_t)) {
    if (state->started || cache) throw std::logic_error("Campus loading already active");
    state->next=0;
    state->begin=State::Clock::now();
    if (const auto* pack=archive()) {
        const auto& entries=pack->list();
        cache.reset(new Slot[entries.size()]);
        // 建筑的局部网格由对应建筑任务直接消费。历史地形差分和按需播放的角色无需预读。
        std::vector<const pack::Entry*> hot;
        for (size_t i=0;i<entries.size();++i) {
            const auto& e=entries[i];
            const auto& name=e.name;
            if (e.record.unpacked<32768 || e.record.transform==pack::TriangleRuns || !onStartup(name,e.record.unpacked))
                continue;
            cache[i].prefetch=true;
            hot.push_back(&e);
        }
        std::sort(hot.begin(),hot.end(),[](const pack::Entry* a,const pack::Entry* b){
            return a->record.unpacked>b->record.unpacked;
        });
        for (auto e:hot) add([e]{fetch(*e);});
    }
    state->started=true;
    // 解码与窗口创建共享内存带宽。限制并发度，给主线程和图形驱动预留执行时间。
    const unsigned parallel=std::max(2u,std::min(4u,std::thread::hardware_concurrency()/2));
    state->remaining=parallel;
    for (unsigned t=0;t<parallel;++t) workers.emplace_back(std::async(std::launch::async,[this]{
#ifdef _WIN32
        // 让窗口和鼠标消息优先于后台解包，线程随本次加载结束而退出。
        SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_BELOW_NORMAL);
#endif
        for (size_t i=state->next++;i<jobs.size();i=state->next++) jobs[i]();
        if (--state->remaining==0) state->end=State::Clock::now();
    }));
}

void LoadingQueue::wait(const std::function<void()>& poll) {
    for (auto& worker:workers) if (worker.valid()) {
        // 在较慢机器上也允许用户缩放地图或预选机位。
        while (poll && worker.wait_for(std::chrono::milliseconds(32))==std::future_status::timeout) poll();
        worker.get();
    }
    if (!jobs.empty() && std::getenv("CAMPUS_LOAD_TRACE")) {
        auto dt=std::chrono::duration_cast<std::chrono::microseconds>(state->end-state->begin);
        std::cout<<"Campus load prepare "<<dt.count()<<" us\n";
    }
    consuming=true;
    jobs.clear();
}
void LoadingQueue::release() {
    wait();
    // 结束预取后拆下整个缓存，后续按需读取（例如首次进入人物模式）不会访问该缓存。
    if (cache) workers.emplace_back(std::async(std::launch::async,
        [](std::unique_ptr<Slot[]> staging){staging.reset();},std::move(cache)));
    consuming=false;
    state->started=false;
}
} // campus
