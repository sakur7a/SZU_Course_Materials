#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
uint64_t campusHash(const void* data, size_t bytes);
size_t campusBound(size_t bytes);
size_t campusEncode(void* out, size_t capacity, const void* in, size_t bytes, int level);
int campusDecode(void* out, size_t bytes, const void* in, size_t packedSize);
#ifdef __cplusplus
}
#endif
