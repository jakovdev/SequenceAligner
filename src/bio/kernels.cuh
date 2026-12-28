#ifndef BIO_KERNELS_CUH
#define BIO_KERNELS_CUH

#ifdef __cplusplus
extern "C" {
#endif

#include "system/types.h"

constexpr uhz TILE_ROWS = 4;
constexpr uhz PROF_CODES = 32;
constexpr unsigned PROFILE_BLOCK = 256;

#define profile_row(m, j) (((usz)(m).off + 3 * (usz)(j)) / TILE_ROWS)
#define profile_tiles(len) (((len) + TILE_ROWS - 1) / TILE_ROWS)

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
	shz *scores;
	void *edges;
	int *prof;
	uhz first, cols;
	usz start, count;
};

struct constants {
	struct meta *meta;
	uhz *order;
	u8 *codes;
	uhz num;
	shz pen;
	shz opn;
	shz ext;
	shz sub[SUB_DIM * SUB_DIM];
};

#ifdef __cplusplus
}
#endif

#endif /* BIO_KERNELS_CUH */
