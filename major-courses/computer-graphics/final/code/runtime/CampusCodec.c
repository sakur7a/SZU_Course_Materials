// 用 C 接口隔开第三方实现。编译器和加载器均使用同一版帧格式及校验函数。
#include "CampusCodec.h"
#include "../vendor/zstd/zstd.c"

uint64_t campusHash(const void* data, size_t bytes) {
    return XXH64(data, bytes, 0);
}
size_t campusBound(size_t bytes) {
    return ZSTD_compressBound(bytes);
}
size_t campusEncode(void* out, size_t capacity, const void* in, size_t bytes, int level) {
    const size_t size = ZSTD_compress(out, capacity, in, bytes, level);
    return ZSTD_isError(size) ? 0 : size;
}
int campusDecode(void* out, size_t bytes, const void* in, size_t packedSize) {
    return ZSTD_decompress(out, bytes, in, packedSize) == bytes;
}
