#ifndef SYSTEM_TYPES_H
#define SYSTEM_TYPES_H

#include <stdint.h>
#include <stddef.h>

/* alignment sizes, products */
typedef size_t usz;
constexpr usz USZ_MAX = SIZE_MAX;

/* bytes, sequence letters */
typedef uint8_t u8;
typedef uint64_t u64;

/* vector types */
typedef uint16_t u16;
typedef uint32_t u32;
typedef int16_t s16;
typedef int32_t s32;

/* scores */
typedef s32 shz;
constexpr shz SHZ_MAX = INT32_MAX;
constexpr shz SHZ_MIN = INT32_MIN;

/* sequence lengths, offsets and counts */
typedef u32 uhz;
constexpr uhz UHZ_MAX = UINT32_MAX;

struct meta {
	uhz off;
	uhz len;
};

constexpr uhz SUB_DIM = 24;
constexpr uhz LUT_SIZE = 1 << 7;

constexpr shz SCORE_MIN = SHZ_MIN / 2;
constexpr s16 SCORE_MIN16 = INT16_MIN / 2;

constexpr uhz SEQ_N_MIN = 2;
constexpr uhz SEQ_LEN_MIN = 1;
constexpr uhz SEQ_LEN_MAX = UHZ_MAX - 1;

#define LEN_BAD(l) ((l) < SEQ_LEN_MIN || (l) > SEQ_LEN_MAX)
#define SEQ_BAD(s) (!*(s))

constexpr usz WINDOW_MIN = 64;
constexpr usz WINDOW_MAX = 1024;

#ifdef __cplusplus
#define restrict __restrict__
#endif

#ifndef _WIN32
#define SECTION(type, name) aligned(alignof(type)), section(name), used, retain
#else
#define SECTION(type, name) aligned(alignof(type)), section(name), used
#endif

#endif /* SYSTEM_TYPES_H */
