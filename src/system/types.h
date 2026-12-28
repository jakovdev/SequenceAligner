#ifndef SYSTEM_TYPES_H
#define SYSTEM_TYPES_H

#include <stdint.h>
#include <stddef.h>

typedef size_t usz;

typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;

typedef int32_t s32;
typedef int16_t s16;
typedef uint8_t u8;

struct meta {
	u32 off, len;
};

constexpr u32 SUB_DIM = 24;
constexpr u32 LUT_SIZE = 1 << 7;

constexpr s32 SCORE_MIN = INT32_MIN / 2;
constexpr s16 SCORE_MIN16 = INT16_MIN / 2;

constexpr u32 SEQ_N_MIN = 2;
constexpr u32 SEQ_LEN_MIN = 1;
constexpr u32 SEQ_LEN_MAX = UINT32_MAX - 1;

#define LEN_BAD(l) ((l) < SEQ_LEN_MIN || (l) > SEQ_LEN_MAX)
#define SEQ_BAD(s) (!*(s))

constexpr u32 WINDOW_MIN = 64;
constexpr u32 WINDOW_MAX = 1024;

#ifdef __cplusplus
#define restrict __restrict__
#endif

#if SIZE_MAX != UINT64_MAX
#error "Unsupported architecture"
#endif

#ifndef _WIN32
#define SECTION(type, name) aligned(alignof(type)), section(name), used, retain
#else
#define SECTION(type, name) aligned(alignof(type)), section(name), used
#endif

#endif /* SYSTEM_TYPES_H */
