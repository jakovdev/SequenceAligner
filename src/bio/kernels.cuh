#ifndef BIO_KERNELS_CUH
#define BIO_KERNELS_CUH

#ifdef __cplusplus
extern "C" {
#endif

#include "system/types.h"

constexpr u32 TILE_ROWS = sizeof(int);
constexpr u32 PROF_CODES = 32;
constexpr unsigned PROFILE_BLOCK = 256;
static_assert(SUB_DIM < PROF_CODES);

#define profile_row(m, j) \
	(((usz)(m).off + (TILE_ROWS - 1) * (usz)(j)) / TILE_ROWS)
#define profile_tiles(len) (((usz)(len) + TILE_ROWS - 1) / TILE_ROWS)

#define KERNEL_VARIANTS(X) \
	X(PROFILE, 20)     \
	X(PROFILE, 12)     \
	X(PROFILE, 16)     \
	X(PROFILE, 24)     \
	X(PROFILE, 28)     \
	X(PROFILE, 32)     \
	X(DIRECT, 16)      \
	X(DIRECT, 24)      \
	X(DIRECT, 32)      \
	X(DIRECT, 36)      \
	X(DIRECT, 40)

enum kernel_type { KERNEL_PROFILE, KERNEL_DIRECT };

struct kernel_args {
	s32 *scores;
	void *edges;
	int *prof;
	u32 first, cols;
	usz start, count;
};

struct constants {
	struct meta *meta;
	u32 *order;
	u8 *codes;
	u32 num;
	s32 pen;
	s32 opn;
	s32 ext;
	s32 sub[SUB_DIM * SUB_DIM];
};

#ifdef __cplusplus
}
#endif

#endif /* BIO_KERNELS_CUH */
