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

#if SIZE_MAX == UINT64_MAX
#define HAVE_NARROW 1
/* Signed half-width size: scores */
typedef int32_t shz;
constexpr shz SHZ_MAX = INT32_MAX;
constexpr shz SHZ_MIN = INT32_MIN;

/* Unsigned half-width size: sequence lengths, offsets and counts */
typedef uint32_t uhz;
constexpr uhz UHZ_MAX = UINT32_MAX;
#elif SIZE_MAX == UINT32_MAX
#define HAVE_NARROW 0
/* Signed half-width size: scores */
typedef int16_t shz;
constexpr shz SHZ_MAX = INT16_MAX;
constexpr shz SHZ_MIN = INT16_MIN;

/* Unsigned half-width size: sequence lengths, offsets and counts */
typedef uint16_t uhz;
constexpr uhz UHZ_MAX = UINT16_MAX;
#else
#error "Unknown architecture"
#endif

typedef int16_t snz;
constexpr snz SNZ_MIN = INT16_MIN;

struct meta {
	uhz off;
	uhz len;
};

constexpr uhz SUB_DIM = 24;
constexpr uhz LUT_SIZE = 1 << 7;

constexpr shz SCORE_MIN = SHZ_MIN / 2;
constexpr snz SCORE_MIN_N = SNZ_MIN / 2;

constexpr uhz SEQ_N_MIN = 2;
constexpr uhz SEQ_LEN_MIN = 1;
constexpr uhz SEQ_LEN_MAX = UHZ_MAX - 1;

#define LEN_BAD(l) (l < SEQ_LEN_MIN || l > SEQ_LEN_MAX)
#define SEQ_BAD(s) (!*s)

constexpr usz WINDOW_MIN = 64;
constexpr usz WINDOW_MAX = 1024;

#if defined(__AVX512BW__)
#define VBYTES 64
#elif defined(__AVX2__)
#define VBYTES 32
#else
#define VBYTES (4 * sizeof(shz))
#endif

#define LANES (VBYTES / sizeof(shz))
#define LANES_N (VBYTES / sizeof(snz))

typedef shz vec [[gnu::vector_size(VBYTES)]];
typedef u8 vec_code [[gnu::vector_size(LANES)]];

typedef snz vecn [[gnu::vector_size(VBYTES)]];
typedef u8 vecn_code [[gnu::vector_size(LANES_N)]];

#ifdef __cplusplus
#define restrict __restrict__
#endif

#ifndef _WIN32
#define SECTION(type, name) aligned(alignof(type)), section(name), used, retain
#else
#define SECTION(type, name) aligned(alignof(type)), section(name), used
#endif

#endif /* SYSTEM_TYPES_H */
